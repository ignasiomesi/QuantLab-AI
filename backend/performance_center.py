"""Consultas y agregaciones de rendimiento para el centro v0.8.1.

Este módulo es deliberadamente de solo lectura desde el punto de vista del
dominio: consume los ledgers y registros append-only existentes y no marca
carteras, ejecuta ciclos, genera decisiones ni modifica modelos.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

from ml_evaluation_store import list_evaluations, list_forecasts
from multiagent_coordinator_store import list_decisions
from virtual_portfolio_store import (
    list_orders,
    list_operations,
    list_positions,
    list_portfolios,
    list_snapshots,
)


LABELS = ("BUY", "SELL", "HOLD")
PORTFOLIO_IDS = ("ml-only", "multiagent-strict", "multiagent-partial")


def _float(value: Any, default: float | None = 0.0) -> float | None:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int = 0) -> int:
    number = _float(value, None)
    return int(number) if number is not None else default


def _date_key(value: Any) -> str:
    return str(value or "")[:10]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _latest_by_session(snapshots: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return one real snapshot per session, preferring the latest observation.

    A dataset replacement can legitimately create two snapshots for a session.
    They must not become duplicate points in a temporal chart. The source rows
    remain untouched; this only canonicalizes the read model.
    """

    selected: dict[str, Mapping[str, Any]] = {}
    for snapshot in snapshots:
        session = _date_key(snapshot.get("session"))
        if not session:
            continue
        previous = selected.get(session)
        if previous is None or str(snapshot.get("observed_at_utc", "")) >= str(previous.get("observed_at_utc", "")):
            selected[session] = snapshot
    return [dict(selected[key]) for key in sorted(selected)]


def _drawdown(history: Sequence[Mapping[str, Any]]) -> tuple[float, float, float]:
    peak = 0.0
    maximum = 0.0
    maximum_pct = 0.0
    for item in history:
        equity = _float(item.get("equity"), None)
        if equity is None:
            continue
        if equity > peak:
            peak = equity
        if peak > 0:
            value = max(0.0, peak - equity)
            pct = value / peak * 100.0
            if value > maximum:
                maximum = value
                maximum_pct = pct
    return maximum, maximum_pct, peak


def _portfolio_report(
    portfolio: Mapping[str, Any],
    snapshots: Sequence[Mapping[str, Any]],
    operations: Sequence[Mapping[str, Any]],
    orders: Sequence[Mapping[str, Any]],
    positions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    history = _latest_by_session(snapshots)
    # Operations are the accounting ledger. A defensive ID set prevents a
    # future join or duplicated read from counting the same fill twice.
    unique_operations: list[dict[str, Any]] = []
    seen_operation_ids: set[str] = set()
    for operation in operations:
        identifier = str(operation.get("operation_id") or "")
        if identifier and identifier in seen_operation_ids:
            continue
        if identifier:
            seen_operation_ids.add(identifier)
        unique_operations.append(dict(operation))

    latest = history[-1] if history else None
    initial_cash = _float(portfolio.get("initial_cash"), 0.0) or 0.0
    available_cash = _float(portfolio.get("cash"), 0.0) or 0.0
    quantities = [
        item for item in positions
        if (_float(item.get("quantity"), 0.0) or 0.0) > 0
    ]
    snapshot_equity = _float(latest.get("equity"), None) if latest else None
    snapshot_cash = _float(latest.get("cash"), None) if latest else None
    snapshot_positions = _float(latest.get("positions_value"), None) if latest else None
    # With no open positions, the cash ledger is also the exact equity even if
    # no mark was stored. Non-empty positions require a real marked snapshot.
    current_equity = snapshot_equity
    if current_equity is None and not quantities:
        current_equity = available_cash
    pnl = current_equity - initial_cash if current_equity is not None else None
    return_pct = pnl / initial_cash * 100.0 if pnl is not None and initial_cash else None

    fees_from_operations = sum((_float(item.get("fee"), 0.0) or 0.0) for item in unique_operations)
    snapshot_fees = _float(latest.get("total_fees"), None) if latest else None
    total_fees = fees_from_operations if unique_operations else (snapshot_fees or 0.0)
    warnings: list[str] = []
    if latest and snapshot_cash is not None and abs(snapshot_cash - available_cash) > 0.000001:
        warnings.append("El efectivo actual difiere del último snapshot marcado; se muestra equity del último snapshot confirmado.")
    if quantities and snapshot_equity is None:
        warnings.append("Hay posiciones abiertas sin un snapshot de precios utilizable; el equity actual no se inventa.")
    if snapshot_fees is not None and unique_operations and abs(snapshot_fees - fees_from_operations) > 0.000001:
        warnings.append("Las comisiones del último snapshot no coinciden con la suma del ledger; requiere auditoría contable.")

    max_drawdown_value, max_drawdown_pct, peak_equity = _drawdown(history)
    if latest:
        # The independently reconstructed history is preferred, but preserve
        # the stored value when it is larger due to snapshots not selected for
        # the chart (for example, a dataset replacement on the same session).
        max_drawdown_value = max(max_drawdown_value, _float(latest.get("max_drawdown_value"), 0.0) or 0.0)
        max_drawdown_pct = max(max_drawdown_pct, _float(latest.get("max_drawdown_pct"), 0.0) or 0.0)
        peak_equity = max(peak_equity, _float(latest.get("peak_equity"), 0.0) or 0.0)

    side_counts = Counter(str(item.get("side") or "").upper() for item in unique_operations)
    if not unique_operations:
        status = "insufficient_data"
        message = "Aún no hay operaciones."
    elif len(history) < 2:
        status = "insufficient_data"
        message = "Sin datos suficientes para una evolución temporal."
    else:
        status = "available"
        message = None

    return {
        "portfolio_id": str(portfolio.get("portfolio_id")),
        "display_name": str(portfolio.get("display_name") or portfolio.get("portfolio_id")),
        "portfolio_type": portfolio.get("portfolio_type"),
        "policy_version": portfolio.get("policy_version"),
        "status": portfolio.get("status"),
        "initial_cash": initial_cash,
        "available_cash": available_cash,
        "current_equity": current_equity,
        "positions_value": snapshot_positions,
        "realized_pnl": _float(latest.get("realized_pnl"), None) if latest else (0.0 if not unique_operations else None),
        "unrealized_pnl": _float(latest.get("unrealized_pnl"), None) if latest else (0.0 if not quantities else None),
        "total_fees": total_fees,
        "dividend_income": _float(latest.get("dividend_income"), 0.0) if latest else 0.0,
        "pnl": pnl,
        "return_pct": return_pct,
        "max_drawdown_value": max_drawdown_value,
        "max_drawdown_pct": max_drawdown_pct,
        "peak_equity": peak_equity,
        "buy_count": side_counts.get("BUY", 0),
        "sell_count": side_counts.get("SELL", 0),
        "operation_count": len(unique_operations),
        "order_count": len(orders),
        "open_position_count": len(quantities),
        "open_positions": [
            {
                "symbol": item.get("symbol"),
                "quantity": _float(item.get("quantity"), 0.0),
                "cost_basis": _float(item.get("cost_basis"), 0.0),
                "average_cost": (
                    (_float(item.get("cost_basis"), 0.0) or 0.0)
                    / (_float(item.get("quantity"), 1.0) or 1.0)
                ),
                "value": None,
            }
            for item in quantities
        ],
        "equity_history": [
            {
                "date": _date_key(item.get("session")),
                "equity": _float(item.get("equity"), None),
                "cash": _float(item.get("cash"), None),
                "positions_value": _float(item.get("positions_value"), None),
                "realized_pnl": _float(item.get("realized_pnl"), None),
                "unrealized_pnl": _float(item.get("unrealized_pnl"), None),
                "dataset_id": item.get("dataset_id"),
                "dataset_sha256": item.get("dataset_sha256"),
            }
            for item in history
        ],
        "operations": [
            {
                "operation_id": item.get("operation_id"),
                "session": item.get("session"),
                "symbol": item.get("symbol"),
                "side": item.get("side"),
                "quantity": _float(item.get("quantity"), None),
                "execution_price": _float(item.get("execution_price"), None),
                "fee": _float(item.get("fee"), None),
                "slippage_cost": _float(item.get("slippage_cost"), None),
            }
            for item in unique_operations[:200]
        ],
        "last_mark_session": latest.get("session") if latest else None,
        "snapshot_count": len(history),
        "data_status": status,
        "data_message": message,
        "warnings": warnings,
        "accounting_note": "Las operaciones se cuentan desde virtual_operations; no se duplican mediante virtual_orders.",
    }


def _metric_value(item: Mapping[str, Any], key: str) -> float | None:
    value = item.get(key)
    return _float(value, None)


def _aggregate_evaluations(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    sample_count = 0
    weighted: Counter[str] = Counter()
    actual_counts: Counter[str] = Counter()
    predicted_counts: Counter[str] = Counter()
    confusion: list[list[int]] | None = None
    values: dict[str, float] = defaultdict(float)
    value_weights: Counter[str] = Counter()
    for record in records:
        predictive = record.get("predictive_metrics") or (record.get("metrics") or {}).get("predictive") or {}
        rows = _int(predictive.get("rows"), 0)
        if rows <= 0:
            rows = _int((record.get("metrics") or {}).get("observations"), 0)
        sample_count += rows
        for field in ("accuracy", "balanced_accuracy", "f1_macro"):
            value = _metric_value(predictive, field)
            if value is not None and rows:
                values[field] += value * rows
                value_weights[field] += rows
        metrics = record.get("metrics") or {}
        for field in ("return_pct", "total_fees", "max_drawdown_pct"):
            value = _metric_value(metrics, field)
            if value is not None:
                values[field] += value
                value_weights[field] += 1
        for label, count in ((predictive.get("actual_distribution") or {}).get("counts") or {}).items():
            actual_counts[str(label)] += _int(count)
        for label, count in ((predictive.get("predicted_distribution") or {}).get("counts") or {}).items():
            predicted_counts[str(label)] += _int(count)
        matrix = predictive.get("confusion_matrix")
        if isinstance(matrix, list) and matrix and all(isinstance(row, list) for row in matrix):
            if confusion is None:
                confusion = [[0 for _ in row] for row in matrix]
            if len(confusion) == len(matrix) and all(len(confusion[i]) == len(matrix[i]) for i in range(len(matrix))):
                for i, row in enumerate(matrix):
                    for j, cell in enumerate(row):
                        confusion[i][j] += _int(cell)
        calibration = predictive.get("calibration") or {}
        brier = _metric_value(calibration, "brier_score_multiclass")
        if brier is not None:
            values["brier_score_multiclass"] += brier
            value_weights["brier_score_multiclass"] += 1
    def weighted_value(field: str) -> float | None:
        weight = value_weights.get(field, 0)
        return values[field] / weight if weight else None
    return {
        "records": len(records),
        "sample_count": sample_count,
        "accuracy": weighted_value("accuracy"),
        "balanced_accuracy": weighted_value("balanced_accuracy"),
        "f1_macro": weighted_value("f1_macro"),
        "return_pct_average": weighted_value("return_pct"),
        "total_fees_sum": values.get("total_fees", 0.0),
        "max_drawdown_pct_average": weighted_value("max_drawdown_pct"),
        "actual_distribution": dict(sorted(actual_counts.items())),
        "predicted_distribution": dict(sorted(predicted_counts.items())),
        "confusion_matrix": confusion,
        "calibration": {
            "brier_score_multiclass_average": weighted_value("brier_score_multiclass"),
            "probabilities_calibrated": False,
            "status": "diagnostic_only_uncalibrated",
        },
    }


def _group_evaluations(records: Sequence[Mapping[str, Any]], field: str) -> list[dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        groups[str(record.get(field) or "unknown")].append(record)
    result = []
    for name in sorted(groups):
        result.append({"name": name, **_aggregate_evaluations(groups[name])})
    return result


def _forecast_summary(forecasts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    evaluated = [item for item in forecasts if str(item.get("status")) == "evaluated"]
    pending = [item for item in forecasts if str(item.get("status")) != "evaluated"]
    correct = [item for item in evaluated if (item.get("evaluation") or {}).get("correct") is True]
    actual = Counter(str((item.get("evaluation") or {}).get("actual_label") or "") for item in evaluated)
    predicted = Counter(str(item.get("predicted_action") or "") for item in forecasts)
    actual = Counter({key: value for key, value in actual.items() if key})
    majority_label = actual.most_common(1)[0][0] if actual else None
    baseline_accuracy = (
        sum(1 for item in evaluated if (item.get("evaluation") or {}).get("actual_label") == majority_label) / len(evaluated)
        if evaluated and majority_label else None
    )

    def group(field: str) -> list[dict[str, Any]]:
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for item in forecasts:
            grouped[str(item.get(field) or "unknown")].append(item)
        output = []
        for name in sorted(grouped):
            rows = grouped[name]
            rows_evaluated = [item for item in rows if str(item.get("status")) == "evaluated"]
            rows_correct = [item for item in rows_evaluated if (item.get("evaluation") or {}).get("correct") is True]
            output.append({
                "name": name,
                "total": len(rows),
                "evaluated": len(rows_evaluated),
                "pending": len(rows) - len(rows_evaluated),
                "correct": len(rows_correct),
                "accuracy": len(rows_correct) / len(rows_evaluated) if rows_evaluated else None,
                "predicted_distribution": dict(Counter(str(item.get("predicted_action") or "") for item in rows)),
            })
        return output

    financial_rows = [
        item for item in evaluated
        if isinstance((item.get("evaluation") or {}).get("financial_result"), Mapping)
    ]
    financial_returns = [
        _float((item.get("evaluation") or {}).get("financial_result", {}).get("return_pct"), None)
        for item in financial_rows
    ]
    financial_returns = [value for value in financial_returns if value is not None]
    result = {
        "total": len(forecasts),
        "evaluated": len(evaluated),
        "pending": len(pending),
        "correct": len(correct),
        "errors": len(evaluated) - len(correct),
        "accuracy": len(correct) / len(evaluated) if evaluated else None,
        "actual_distribution": dict(sorted(actual.items())),
        "predicted_distribution": dict(sorted(predicted.items())),
        "majority_baseline": {
            "available": baseline_accuracy is not None,
            "evaluated_samples": len(evaluated),
            "always_class": majority_label,
            "accuracy": baseline_accuracy,
        },
        "by_asset": group("symbol"),
        "by_model_version": group("model_version"),
        "financial_simulation": {
            "evaluated_with_financial_result": len(financial_returns),
            "return_pct_sum": sum(financial_returns) if financial_returns else None,
            "note": "Resultado financiero de la simulación, separado de la exactitud direccional; no es probabilidad de beneficio.",
        },
        "sample_limit": 500,
        "warnings": [
            "Las probabilidades de los pronósticos no están calibradas y no son garantías de confianza.",
            "La exactitud direccional y la rentabilidad virtual se muestran como métricas distintas.",
        ],
    }
    return result


def _coordination_summary(decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    evaluated = [item for item in decisions if isinstance(item.get("outcome"), Mapping)]
    correct = [item for item in evaluated if (item.get("outcome") or {}).get("correct") is True]

    def group(field: str) -> list[dict[str, Any]]:
        grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for item in decisions:
            grouped[str(item.get(field) or "unknown")].append(item)
        result = []
        for name in sorted(grouped):
            rows = grouped[name]
            done = [row for row in rows if isinstance(row.get("outcome"), Mapping)]
            good = [row for row in done if (row.get("outcome") or {}).get("correct") is True]
            result.append({
                "name": name,
                "total": len(rows),
                "evaluated": len(done),
                "pending": len(rows) - len(done),
                "correct": len(good),
                "accuracy": len(good) / len(done) if done else None,
            })
        return result

    return {
        "total": len(decisions),
        "evaluated": len(evaluated),
        "pending": len(decisions) - len(evaluated),
        "correct": len(correct),
        "errors": len(evaluated) - len(correct),
        "accuracy": len(correct) / len(evaluated) if evaluated else None,
        "by_asset": group("symbol"),
        "by_policy": group("policy_version"),
        "warning": "No se presentan probabilidades de beneficio: las salidas de noticias y régimen no están calibradas como rentabilidad.",
    }


def build_performance_center(
    *,
    portfolios: Sequence[Mapping[str, Any]],
    snapshots: Mapping[str, Sequence[Mapping[str, Any]]],
    operations: Mapping[str, Sequence[Mapping[str, Any]]],
    orders: Mapping[str, Sequence[Mapping[str, Any]]],
    positions: Mapping[str, Sequence[Mapping[str, Any]]],
    evaluations: Sequence[Mapping[str, Any]],
    forecasts: Sequence[Mapping[str, Any]],
    decisions: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    reports = [
        _portfolio_report(
            portfolio,
            snapshots.get(str(portfolio.get("portfolio_id")), ()),
            operations.get(str(portfolio.get("portfolio_id")), ()),
            orders.get(str(portfolio.get("portfolio_id")), ()),
            positions.get(str(portfolio.get("portfolio_id")), ()),
        )
        for portfolio in portfolios
    ]
    reports.sort(key=lambda item: item["portfolio_id"])
    portfolio_warnings = [warning for report in reports for warning in report["warnings"]]
    evaluation_records = []
    for record in evaluations:
        predictive = record.get("predictive_metrics") or (record.get("metrics") or {}).get("predictive") or {}
        metrics = record.get("metrics") or {}
        policy = record.get("evaluation_policy") or {}
        evaluation_records.append({
            "evaluation_id": record.get("evaluation_id"),
            "symbol": record.get("symbol"),
            "model_id": record.get("model_id"),
            "model_version": record.get("model_version"),
            "evaluation_period": record.get("evaluation_period"),
            "dataset_id": record.get("dataset_id"),
            "dataset_sha256": record.get("dataset_sha256"),
            "sample_count": _int(predictive.get("rows"), 0),
            "accuracy": _metric_value(predictive, "accuracy"),
            "balanced_accuracy": _metric_value(predictive, "balanced_accuracy"),
            "f1_macro": _metric_value(predictive, "f1_macro"),
            "return_pct": _metric_value(metrics, "return_pct"),
            "equity": _metric_value(metrics, "equity"),
            "total_fees": _metric_value(metrics, "total_fees"),
            "point_in_time_safe": bool(policy.get("point_in_time_safe", False)),
            "point_in_time_status": policy.get("point_in_time_status"),
            "prospective": bool(policy.get("prospective", False)),
            "test_previously_examined": bool(policy.get("test_previously_examined", False)),
        })
    backtest = {
        "record_count": len(evaluations),
        "sample_count": sum(item["sample_count"] for item in evaluation_records),
        "by_asset": _group_evaluations(evaluations, "symbol"),
        "by_model_version": _group_evaluations(evaluations, "model_version"),
        "by_period": _group_evaluations(evaluations, "evaluation_period"),
        "records": evaluation_records,
        "warnings": sorted({
            "El dataset histórico no demuestra integridad point-in-time completa; estos registros no son equivalentes a una evaluación prospectiva."
            for item in evaluations
            if not bool((item.get("evaluation_policy") or {}).get("point_in_time_safe", False))
        }),
    }
    return {
        "version": "0.8.1",
        "generated_at_utc": _utc_now(),
        "mode": "PAPER_ONLY",
        "portfolios": reports,
        "portfolio_comparison": [
            {
                "portfolio_id": report["portfolio_id"],
                "display_name": report["display_name"],
                "initial_cash": report["initial_cash"],
                "available_cash": report["available_cash"],
                "current_equity": report["current_equity"],
                "return_pct": report["return_pct"],
                "operation_count": report["operation_count"],
                "open_position_count": report["open_position_count"],
                "data_status": report["data_status"],
            }
            for report in reports
        ],
        "agents": {
            "ml_prospective": _forecast_summary(forecasts),
            "multiagent_prospective": _coordination_summary(decisions),
            "backtest": backtest,
            "metric_separation": {
                "directional_prediction": "Exactitud de BUY/SELL/HOLD frente a la etiqueta posterior confirmada.",
                "virtual_financial_result": "Patrimonio, PnL y operaciones virtuales; no demuestra causalidad predictiva.",
                "probability_warning": "Sentimiento y régimen no se presentan como probabilidades calibradas de beneficio.",
            },
        },
        "warnings": sorted(set(portfolio_warnings + backtest["warnings"])),
        "data_policy": {
            "historical_points_are_real": True,
            "no_synthetic_points_added": True,
            "prospective_and_retrospective_separated": True,
            "source": "SQLite append-only ledgers and evaluation stores",
        },
    }


def performance_center() -> dict[str, Any]:
    """Build the production read model from the existing SQLite stores."""

    portfolios = list_portfolios()
    identifiers = {str(item.get("portfolio_id")) for item in portfolios}
    snapshots = {identifier: list_snapshots(identifier, limit=2000) for identifier in identifiers}
    operations = {identifier: list_operations(identifier, limit=1000) for identifier in identifiers}
    orders = {identifier: list_orders(identifier, limit=500) for identifier in identifiers}
    positions = {identifier: list_positions(identifier) for identifier in identifiers}
    return build_performance_center(
        portfolios=portfolios,
        snapshots=snapshots,
        operations=operations,
        orders=orders,
        positions=positions,
        evaluations=list_evaluations(500),
        forecasts=list_forecasts(500),
        decisions=list_decisions(limit=500),
    )
