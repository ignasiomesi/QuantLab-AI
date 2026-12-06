from datetime import date, timedelta
from decimal import Decimal

import pytest

import main
from market_calendar import is_nyse_session, next_nyse_session
from ml_evaluation_store import ForecastConflictError, evaluate_forecast, get_forecast, list_forecasts, save_forecast
from prospective import ProspectiveContext, ProspectiveContextError, evaluate_pending_forecasts, prospective_context, provider_status
from temporal_data import TemporalDataset


def business_days(start: date, count: int) -> list[date]:
    days = []
    current = start
    while len(days) < count:
        if is_nyse_session(current):
            days.append(current)
        current += timedelta(days=1)
    return days


def fixture_dataset(count: int = 25) -> TemporalDataset:
    days = business_days(date(2024, 1, 2), count)
    rows = []
    for index, current in enumerate(days):
        price = Decimal("100") + Decimal(index)
        rows.append({
            "date": current.isoformat(),
            "prices": {symbol: price for symbol in ("AAPL", "MSFT", "NVDA")},
            "volumes": {symbol: Decimal("100000") for symbol in ("AAPL", "MSFT", "NVDA")},
        })
    return TemporalDataset(
        rows=rows,
        events=[],
        metadata={
            "dataset": "HISTORICAL_RAW_PIT",
            "dataset_id": "fixture-prospective-v1",
            "sha256": "fixture-prospective-sha",
            "provider": "fixture-only",
            "point_in_time_safe": False,
            "point_in_time_status": "as_of_bounded_not_proven",
            "point_in_time_warning": "Fixture local; no provider timestamps.",
        },
        symbols={"AAPL": "XNAS:AAPL", "MSFT": "XNAS:MSFT", "NVDA": "XNAS:NVDA"},
    )


def forecast_payload(dataset: TemporalDataset, observation: str, target: str) -> dict[str, object]:
    return {
        "model_id": "model-fixture-prospective",
        "model_version": "logistic-regression-v1",
        "dataset_id": dataset.metadata["dataset_id"],
        "dataset_sha256": dataset.metadata["sha256"],
        "symbol": "AAPL",
        "observation_date": observation,
        "observed_through": observation,
        "target_date": target,
        "predicted_action": "BUY",
        "original_prediction": "BUY",
        "probabilities": {"BUY": 0.8, "SELL": 0.1, "HOLD": 0.1},
        "features": {"return_1d": 0.01},
        "risk_action": "BUY",
        "risk_reason": "Señal BUY aprobada.",
        "confidence": 0.8,
        "target": {"buy_threshold": 0.002, "sell_threshold": -0.002},
        "prospective": True,
    }


def test_nyse_calendar_handles_weekends_and_full_day_holidays():
    assert next_nyse_session(date(2024, 1, 12)) == date(2024, 1, 16)
    assert is_nyse_session(date(2024, 1, 15)) is False
    assert next_nyse_session(date(2024, 7, 3)) == date(2024, 7, 5)


def test_prospective_context_rejects_old_or_already_known_observations():
    dataset = fixture_dataset()
    with pytest.raises(ProspectiveContextError, match="última sesión conocida"):
        prospective_context(dataset, observation_date=date.fromisoformat(dataset.rows[-2]["date"]))
    context = prospective_context(dataset, now_date=date.fromisoformat(dataset.rows[-1]["date"]))
    assert context.observation_date == date.fromisoformat(dataset.rows[-1]["date"])
    assert context.target_date > context.current_new_york_date


def test_forecast_registry_is_idempotent_and_evaluation_keeps_prediction_immutable(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "tracking.sqlite3"))
    dataset = fixture_dataset()
    payload = forecast_payload(dataset, dataset.rows[-2]["date"], dataset.rows[-1]["date"])
    first = save_forecast(payload)
    retry = save_forecast(payload)
    assert retry["forecast_id"] == first["forecast_id"]
    assert len(list_forecasts()) == 1

    evaluated = evaluate_forecast(first["forecast_id"], {
        "evaluated_at_utc": "2024-02-12T22:00:00+00:00",
        "actual_label": "BUY",
        "actual_forward_return": 0.01,
        "correct": True,
        "financial_result": {"return_pct": 0.5},
    })
    assert evaluated["status"] == "evaluated"
    assert evaluated["predicted_action"] == "BUY"
    assert evaluated["evaluation"]["actual_label"] == "BUY"
    assert get_forecast(first["forecast_id"])["probabilities"] == payload["probabilities"]
    assert evaluate_forecast(first["forecast_id"], evaluated["evaluation"])["status"] == "evaluated"
    with pytest.raises(ForecastConflictError):
        evaluate_forecast(first["forecast_id"], {"actual_label": "SELL", "correct": False})


def test_pending_forecast_is_evaluated_only_after_target_is_present(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "tracking.sqlite3"))
    dataset = fixture_dataset()
    observation = dataset.rows[-2]["date"]
    target = dataset.rows[-1]["date"]
    stored = save_forecast(forecast_payload(dataset, observation, target))

    result = evaluate_pending_forecasts(dataset)
    assert [item["forecast_id"] for item in result["evaluated"]] == [stored["forecast_id"]]
    assert result["evaluated"][0]["evaluation"]["actual_label"] == "BUY"
    assert result["evaluated"][0]["evaluation"]["financial_result"]["fees"] == pytest.approx(0.04)


def test_stale_context_does_not_fabricate_a_new_session():
    dataset = fixture_dataset()
    latest = date.fromisoformat(dataset.rows[-1]["date"])
    with pytest.raises(ProspectiveContextError, match="transcurrió|obsoletos"):
        prospective_context(dataset, now_date=latest + timedelta(days=10))


def test_api_forecast_keeps_model_prediction_separate_from_risk_decision(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "api-tracking.sqlite3"))
    dataset = fixture_dataset()
    latest = date.fromisoformat(dataset.rows[-1]["date"])
    metadata = {
        "dataset_id": dataset.metadata["dataset_id"],
        "dataset": "HISTORICAL_RAW_PIT",
        "model_version": "logistic-regression-v1",
        "symbol": "AAPL",
        "target": {"buy_threshold": 0.002, "sell_threshold": -0.002},
    }
    monkeypatch.setattr(main, "load_model", lambda model_id: (metadata, object()))
    monkeypatch.setattr(main, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setattr(main, "predict", lambda model, features: {
        "action": "SELL",
        "probabilities": {"BUY": 0.3, "SELL": 0.4, "HOLD": 0.3},
        "confidence": 0.4,
        "explanation": [],
    })
    monkeypatch.setattr(
        main,
        "prospective_context",
        lambda dataset, observation_date=None: ProspectiveContext(latest, date(2099, 1, 4), 0, latest),
    )

    result = main.agent_forecast(main.AgentForecastRequest(model_id="fixture-model"))
    assert result["original_prediction"] == "SELL"
    assert result["predicted_action"] == "SELL"
    assert result["risk_action"] == "HOLD"
    assert result["risk_abstained"] is True
    assert result["status"] == "pending"
    assert result["actual_label"] is None

    monkeypatch.setattr(main, "predict", lambda model, features: {
        "action": "SELL",
        "probabilities": {"BUY": 0.1, "SELL": 0.8, "HOLD": 0.1},
        "confidence": 0.8,
        "explanation": [],
    })
    approved = main.agent_forecast(main.AgentForecastRequest(model_id="fixture-model-high-conf"))
    assert approved["original_prediction"] == "SELL"
    assert approved["risk_action"] == "SELL"
    assert approved["decision_action"] == "SELL"
    assert approved["risk_abstained"] is False


def test_provider_status_never_exposes_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("OHLC_API_KEY", "fixture-secret-must-not-leak")
    status = provider_status(fixture_dataset())
    assert status["configured"] is True
    assert "fixture-secret-must-not-leak" not in repr(status)
