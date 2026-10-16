from datetime import date

import pytest

from ml_evaluation import build_evaluation_diagnostics, build_prediction_diagnostics
from ml_evaluation_store import get_evaluation, list_evaluations, save_evaluation, save_forecast, list_forecasts
from ml_agent import load_model


def diagnostic_decisions(count: int = 36) -> list[dict[str, object]]:
    labels = ["BUY", "SELL", "HOLD"]
    decisions = []
    for index in range(count):
        actual = labels[index % 3]
        predicted = actual if index % 4 else ("SELL" if actual == "BUY" else "BUY")
        decisions.append({
            "date": date(2025, 1, 1).isoformat(),
            "actual_label": actual,
            "predicted_action": predicted,
            "action": predicted,
            "probabilities": {label: (0.8 if label == predicted else 0.1) for label in labels},
        })
    return decisions


def test_prediction_diagnostics_include_confusion_per_class_and_baseline():
    result = build_prediction_diagnostics(diagnostic_decisions())

    assert result["rows"] == 36
    assert result["labels"] == ["BUY", "SELL", "HOLD"]
    assert sum(sum(row) for row in result["confusion_matrix"]) == 36
    assert set(result["class_metrics"]) == {"BUY", "SELL", "HOLD"}
    assert result["actual_distribution"]["counts"] == {"BUY": 12, "SELL": 12, "HOLD": 12}
    assert result["majority_baseline"]["always_class"] == "BUY"
    assert result["calibration"]["sample_sufficient"] is True
    assert result["calibration"]["brier_score_multiclass"] is not None
    assert len(result["stability"]["blocks"]) == 4


def test_evaluation_diagnostics_separate_virtual_costs():
    decisions = diagnostic_decisions(4)
    result = build_evaluation_diagnostics(
        decisions=decisions,
        trades=[
            {"side": "BUY", "quantity": 1, "raw_price": 10, "price": 10.01, "fee": 0.02},
            {"side": "SELL", "quantity": 1, "raw_price": 11, "price": 10.99, "fee": 0.02},
        ],
        history=[{"date": "2025-01-01"}, {"date": "2025-01-02"}],
        initial_cash=15.0,
        slippage_pct=0.05,
    )

    assert result["financial"]["fees_total"] == pytest.approx(0.04)
    assert result["financial"]["estimated_slippage_cost"] == pytest.approx(0.02)
    assert result["financial"]["max_concentration_pct"] == 100.0
    assert result["predictive"]["rows"] == 4


def test_evaluation_store_is_append_only_and_reproducible(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "evaluations.sqlite3"))
    base = {
        "model_id": "model-fixture-1",
        "model_version": "logistic-regression-v1",
        "dataset": "HISTORICAL_RAW_PIT",
        "provenance": {"dataset_id": "dataset-1", "sha256": "hash-1"},
        "symbol": "AAPL",
        "evaluation_period": "validation",
        "metrics": {"equity": 15.2, "return_pct": 1.3},
        "predictive_metrics": build_prediction_diagnostics(diagnostic_decisions()),
        "decisions": diagnostic_decisions(),
        "trades": [],
    }
    first = save_evaluation(base)
    second = save_evaluation(base)
    records = list_evaluations()

    assert first["evaluation_id"] != second["evaluation_id"]
    assert len(records) == 2
    assert get_evaluation(first["evaluation_id"])["evaluation_id"] == first["evaluation_id"]
    assert get_evaluation(second["evaluation_id"])["evaluation_id"] == second["evaluation_id"]


def test_forecast_store_keeps_prediction_without_future_label(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "forecasts.sqlite3"))
    forecast = save_forecast({
        "model_id": "model-fixture-1",
        "model_version": "logistic-regression-v1",
        "dataset_id": "dataset-1",
        "dataset_sha256": "hash-1",
        "symbol": "AAPL",
        "observation_date": "2025-01-02",
        "predicted_action": "BUY",
        "confidence": 0.7,
        "actual_label": None,
        "prospective": True,
    })
    assert forecast["actual_label"] is None
    assert list_forecasts()[0]["prospective"] is True


def test_invalid_model_identifier_is_rejected_without_path_access():
    with pytest.raises(ValueError, match="inválido"):
        load_model("../not-a-model")
