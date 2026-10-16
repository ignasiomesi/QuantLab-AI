"""Diagnósticos reproducibles del agente ML.

Este módulo separa la calidad de clasificación de los resultados financieros.
No modifica el modelo, sus umbrales ni el motor de ejecución virtual.
"""
from __future__ import annotations

from collections import Counter
from math import isfinite
from typing import Any, Mapping, Sequence


CLASS_LABELS = ("BUY", "SELL", "HOLD")


def _round(value: float | None) -> float | None:
    return None if value is None else round(float(value), 10)


def _counts(values: Sequence[str]) -> dict[str, int]:
    counter = Counter(values)
    return {label: int(counter.get(label, 0)) for label in CLASS_LABELS}


def _shares(counts: Mapping[str, int], rows: int) -> dict[str, float]:
    return {
        label: _round(counts.get(label, 0) / rows) if rows else 0.0
        for label in CLASS_LABELS
    }


def _classification_metrics(actual: Sequence[str], predicted: Sequence[str]) -> dict[str, Any]:
    rows = len(actual)
    matrix = [[0 for _ in CLASS_LABELS] for _ in CLASS_LABELS]
    for observed, forecast in zip(actual, predicted):
        if observed in CLASS_LABELS and forecast in CLASS_LABELS:
            matrix[CLASS_LABELS.index(observed)][CLASS_LABELS.index(forecast)] += 1

    class_metrics: dict[str, dict[str, float | int]] = {}
    recalls: list[float] = []
    f1_values: list[float] = []
    for index, label in enumerate(CLASS_LABELS):
        true_positive = matrix[index][index]
        actual_count = sum(matrix[index])
        predicted_count = sum(matrix[row][index] for row in range(len(CLASS_LABELS)))
        precision = true_positive / predicted_count if predicted_count else 0.0
        recall = true_positive / actual_count if actual_count else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
        recalls.append(recall)
        f1_values.append(f1)
        class_metrics[label] = {
            "precision": _round(precision),
            "recall": _round(recall),
            "f1": _round(f1),
            "support": actual_count,
            "predicted_count": predicted_count,
            "actual_share": _round(actual_count / rows) if rows else 0.0,
            "predicted_share": _round(predicted_count / rows) if rows else 0.0,
        }

    accuracy = sum(matrix[index][index] for index in range(len(CLASS_LABELS))) / rows if rows else None
    balanced_accuracy = sum(recalls) / len(CLASS_LABELS) if rows else None
    macro_f1 = sum(f1_values) / len(CLASS_LABELS) if rows else None
    return {
        "rows": rows,
        "labels": list(CLASS_LABELS),
        "confusion_matrix": matrix,
        "accuracy": _round(accuracy),
        "balanced_accuracy": _round(balanced_accuracy),
        "f1_macro": _round(macro_f1),
        "class_metrics": class_metrics,
        "actual_distribution": {
            "counts": _counts(actual),
            "shares": _shares(_counts(actual), rows),
        },
        "predicted_distribution": {
            "counts": _counts(predicted),
            "shares": _shares(_counts(predicted), rows),
        },
    }


def _majority_baseline(actual: Sequence[str]) -> dict[str, Any]:
    counts = _counts(actual)
    majority = max(CLASS_LABELS, key=lambda label: (counts[label], -CLASS_LABELS.index(label))) if actual else None
    predicted = [majority] * len(actual) if majority else []
    metrics = _classification_metrics(list(actual), predicted)
    return {
        "always_class": majority,
        "class_counts": counts,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "f1_macro": metrics["f1_macro"],
    }


def _calibration_diagnostics(
    decisions: Sequence[Mapping[str, Any]],
    actual: Sequence[str],
    predicted: Sequence[str],
) -> dict[str, Any]:
    candidates = []
    for decision, observed, forecast in zip(decisions, actual, predicted):
        probabilities = decision.get("probabilities")
        if not isinstance(probabilities, Mapping):
            continue
        values = {label: float(probabilities.get(label, 0.0)) for label in CLASS_LABELS}
        if any(not isfinite(value) or value < 0 for value in values.values()):
            continue
        candidates.append((max(values.values()), observed == forecast))

    rows = len(candidates)
    bin_edges = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0000001)
    reliability: list[dict[str, Any]] = []
    weighted_gap = 0.0
    for index in range(len(bin_edges) - 1):
        lower, upper = bin_edges[index], bin_edges[index + 1]
        bucket = [item for item in candidates if lower <= item[0] < upper]
        mean_confidence = sum(item[0] for item in bucket) / len(bucket) if bucket else None
        accuracy = sum(1 for _, correct in bucket if correct) / len(bucket) if bucket else None
        if bucket and mean_confidence is not None and accuracy is not None:
            weighted_gap += len(bucket) / rows * abs(mean_confidence - accuracy)
        reliability.append({
            "lower": lower,
            "upper": min(1.0, upper),
            "rows": len(bucket),
            "mean_confidence": _round(mean_confidence),
            "accuracy": _round(accuracy),
        })

    brier_values: list[float] = []
    for decision, observed in zip(decisions, actual):
        probabilities = decision.get("probabilities")
        if not isinstance(probabilities, Mapping):
            continue
        values = [float(probabilities.get(label, 0.0)) for label in CLASS_LABELS]
        if len(values) == 3 and all(isfinite(value) for value in values):
            brier_values.append(sum((value - (1.0 if label == observed else 0.0)) ** 2 for value, label in zip(values, CLASS_LABELS)))

    sufficient = rows >= 30
    return {
        "rows": rows,
        "sample_sufficient": sufficient,
        "brier_score_multiclass": _round(sum(brier_values) / len(brier_values)) if brier_values else None,
        "expected_calibration_error": _round(weighted_gap) if rows else None,
        "reliability_curve": reliability,
        "probabilities_calibrated": False,
        "status": "diagnostic_only_uncalibrated" if sufficient else "insufficient_sample",
        "warning": "Las probabilidades proceden del clasificador sin calibración y no son garantías de confianza.",
    }


def _stability(decisions: Sequence[Mapping[str, Any]], actual: Sequence[str], predicted: Sequence[str]) -> dict[str, Any]:
    rows = len(actual)
    if not rows:
        return {"blocks": [], "predicted_share_range": {}, "dominant_class": None, "dominant_share": None}
    block_count = min(4, rows)
    blocks: list[dict[str, Any]] = []
    for block_index in range(block_count):
        start = rows * block_index // block_count
        end = rows * (block_index + 1) // block_count
        block_actual = list(actual[start:end])
        block_predicted = list(predicted[start:end])
        metrics = _classification_metrics(block_actual, block_predicted)
        block_decisions = decisions[start:end]
        blocks.append({
            "block": block_index + 1,
            "start_date": block_decisions[0].get("date") if block_decisions else None,
            "end_date": block_decisions[-1].get("date") if block_decisions else None,
            "rows": len(block_actual),
            "accuracy": metrics["accuracy"],
            "predicted_distribution": metrics["predicted_distribution"],
            "error_rate": _round(1 - metrics["accuracy"]) if metrics["accuracy"] is not None else None,
        })
    shares_by_class = {
        label: [float(block["predicted_distribution"]["shares"][label]) for block in blocks]
        for label in CLASS_LABELS
    }
    overall_counts = _counts(predicted)
    return {
        "blocks": blocks,
        "predicted_share_range": {
            label: {"min": _round(min(values)), "max": _round(max(values))}
            for label, values in shares_by_class.items()
        },
        "dominant_class": max(CLASS_LABELS, key=lambda label: (overall_counts[label], -CLASS_LABELS.index(label))) if predicted else None,
        "dominant_share": _round(max(_shares(overall_counts, rows).values())) if predicted else None,
    }


def build_prediction_diagnostics(decisions: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    evaluated = [
        decision for decision in decisions
        if decision.get("actual_label") in CLASS_LABELS and decision.get("predicted_action") in CLASS_LABELS
    ]
    actual = [str(item["actual_label"]) for item in evaluated]
    predicted = [str(item["predicted_action"]) for item in evaluated]
    metrics = _classification_metrics(actual, predicted)
    result = {
        **metrics,
        "majority_baseline": _majority_baseline(actual),
        "errors": {
            "count": sum(observed != forecast for observed, forecast in zip(actual, predicted)),
            "error_rate": _round(sum(observed != forecast for observed, forecast in zip(actual, predicted)) / len(actual)) if actual else None,
            "by_actual": {
                label: sum(observed == label and observed != forecast for observed, forecast in zip(actual, predicted))
                for label in CLASS_LABELS
            },
        },
    }
    result["calibration"] = _calibration_diagnostics(evaluated, actual, predicted)
    result["stability"] = _stability(evaluated, actual, predicted)
    return result


def _active_days(history: Sequence[Mapping[str, Any]], trades: Sequence[Mapping[str, Any]]) -> int:
    quantity = 0.0
    active = 0
    ordered_trades = sorted(trades, key=lambda item: str(item.get("date", "")))
    trade_index = 0
    for point in sorted(history, key=lambda item: str(item.get("date", ""))):
        point_date = str(point.get("date", ""))
        while trade_index < len(ordered_trades) and str(ordered_trades[trade_index].get("date", "")) <= point_date:
            trade = ordered_trades[trade_index]
            amount = float(trade.get("quantity", 0.0))
            quantity += amount if trade.get("side") == "BUY" else -amount
            trade_index += 1
        if quantity > 1e-12:
            active += 1
    return active


def build_financial_diagnostics(
    *,
    decisions: Sequence[Mapping[str, Any]],
    trades: Sequence[Mapping[str, Any]],
    history: Sequence[Mapping[str, Any]],
    initial_cash: float,
    slippage_pct: float,
) -> dict[str, Any]:
    decision_counts = _counts([str(item.get("action")) for item in decisions if item.get("action") in CLASS_LABELS])
    predicted_counts = _counts([str(item.get("predicted_action")) for item in decisions if item.get("predicted_action") in CLASS_LABELS])
    fee_total = sum(float(trade.get("fee", 0.0)) for trade in trades)
    slippage_values: list[float] = []
    for trade in trades:
        if trade.get("raw_price") is None:
            continue
        raw_price = float(trade["raw_price"])
        execution_price = float(trade.get("price", 0.0))
        quantity = float(trade.get("quantity", 0.0))
        if trade.get("side") == "BUY":
            slippage_values.append(max(0.0, execution_price - raw_price) * quantity)
        else:
            slippage_values.append(max(0.0, raw_price - execution_price) * quantity)
    observations = len(history)
    active_days = _active_days(history, trades)
    return {
        "decision_counts": decision_counts,
        "predicted_decision_counts": predicted_counts,
        "trade_count": len(trades),
        "buy_count": sum(trade.get("side") == "BUY" for trade in trades),
        "sell_count": sum(trade.get("side") == "SELL" for trade in trades),
        "trade_frequency_per_observation": _round(len(trades) / observations) if observations else 0.0,
        "time_in_market_pct": _round(active_days / observations * 100) if observations else 0.0,
        "active_observations": active_days,
        "observations": observations,
        "fees_total": _round(fee_total),
        "estimated_slippage_cost": _round(sum(slippage_values)) if slippage_values else None,
        "slippage_pct": slippage_pct,
        "initial_cash": initial_cash,
        "max_concentration_pct": 100.0 if trades else 0.0,
        "single_asset_experiment": True,
        "interpretation": "La calidad de clasificación y la rentabilidad simulada se informan por separado; este experimento concentra el 100% de la posición en un solo activo.",
    }


def build_evaluation_diagnostics(
    *,
    decisions: Sequence[Mapping[str, Any]],
    trades: Sequence[Mapping[str, Any]],
    history: Sequence[Mapping[str, Any]],
    initial_cash: float,
    slippage_pct: float,
) -> dict[str, Any]:
    return {
        "predictive": build_prediction_diagnostics(decisions),
        "financial": build_financial_diagnostics(
            decisions=decisions,
            trades=trades,
            history=history,
            initial_cash=initial_cash,
            slippage_pct=slippage_pct,
        ),
    }
