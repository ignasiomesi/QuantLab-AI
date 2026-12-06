from datetime import date, timedelta
from decimal import Decimal

import ml_agent
import ml_backtest
from ml_agent import load_model, predict, train_model
from ml_features import feature_vector_for_observation
from ml_risk import apply_risk_policy
from temporal_data import TemporalDataset


def business_days(start: date, count: int) -> list[date]:
    values = []
    current = start
    while len(values) < count:
        if current.weekday() < 5:
            values.append(current)
        current += timedelta(days=1)
    return values


def ml_fixture(count: int = 90) -> TemporalDataset:
    days = business_days(date(2023, 1, 3), count)
    # Rows are represented once per date, with all three symbols included.
    rows = []
    for index, current in enumerate(days):
        base = Decimal(str(100 + ((index % 9) - 4) * 1.7 + ((index // 6) % 5) * 2.3))
        prices = {symbol: (base / Decimal("10") if index >= 40 else base) for symbol in ("AAPL", "MSFT", "NVDA")}
        volumes = {symbol: (Decimal("100000") if index >= 40 else Decimal("10000")) for symbol in ("AAPL", "MSFT", "NVDA")}
        rows.append({"date": current.isoformat(), "prices": prices, "volumes": volumes})
    split_date = days[40].isoformat()
    return TemporalDataset(
        rows=rows,
        events=[{
            "id": "fixture-nvda-split",
            "symbol": "AAPL",
            "action_type": "split",
            "ex_date": split_date,
            "availability_date": split_date,
            "split_from": "1",
            "split_to": "10",
            "cash_amount": None,
            "currency_code": None,
        }],
        metadata={
            "dataset_id": "fixture-ml-v1",
            "sha256": "fixture-sha256",
            "provider": "fixture-only",
            "point_in_time_safe": False,
            "point_in_time_status": "as_of_bounded_not_proven",
            "point_in_time_warning": "Fixture; no provider data.",
        },
        symbols={"AAPL": "XNAS:AAPL", "MSFT": "XNAS:MSFT", "NVDA": "XNAS:NVDA"},
    )


def test_features_are_causal_and_split_continuous():
    dataset = ml_fixture()
    before = feature_vector_for_observation(dataset, "AAPL", 30)

    changed_rows = [dict(row) for row in dataset.rows]
    for row in changed_rows[31:]:
        row["prices"] = {symbol: value * Decimal("3") for symbol, value in row["prices"].items()}
    changed = TemporalDataset(changed_rows, dataset.events, dataset.metadata, dataset.symbols)
    after = feature_vector_for_observation(changed, "AAPL", 30)
    assert before == after

    after_split = feature_vector_for_observation(dataset, "AAPL", 40)
    assert abs(after_split["return_1d"]) < 0.2


def test_model_training_is_chronological_and_reproducible(tmp_path, monkeypatch):
    dataset = ml_fixture()
    monkeypatch.setattr(ml_agent, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setenv("QUANTLAB_MODEL_DIR", str(tmp_path / "models"))

    first = train_model(symbol="AAPL")
    second = train_model(symbol="AAPL")

    assert first["dataset_id"] == "fixture-ml-v1"
    assert first["training"]["purged_rows"] >= 1
    assert first["periods"]["development"]["end_date"] < first["periods"]["validation"]["start_date"]
    assert first["periods"]["validation"]["end_date"] < first["periods"]["test"]["start_date"]
    assert first["validation"] == second["validation"]
    assert first["test"] == second["test"]

    _, model = load_model(first["model_id"])
    features = feature_vector_for_observation(dataset, "AAPL", 60)
    assert predict(model, features) == predict(model, features)


def test_risk_policy_blocks_invalid_virtual_orders():
    low_confidence = apply_risk_policy(
        predicted_action="BUY",
        probabilities={"BUY": 0.4, "SELL": 0.3, "HOLD": 0.3},
        cash=Decimal("15"),
        held_quantity=Decimal("0"),
        fee=Decimal("0.02"),
    )
    short_attempt = apply_risk_policy(
        predicted_action="SELL",
        probabilities={"BUY": 0.1, "SELL": 0.8, "HOLD": 0.1},
        cash=Decimal("15"),
        held_quantity=Decimal("0"),
        fee=Decimal("0.02"),
    )
    assert low_confidence.action == "HOLD"
    assert short_attempt.action == "HOLD"

    position_agnostic_sell = apply_risk_policy(
        predicted_action="SELL",
        probabilities={"BUY": 0.1, "SELL": 0.6, "HOLD": 0.3},
        cash=Decimal("15"),
        held_quantity=None,
        fee=Decimal("0.02"),
    )
    low_conf_agnostic_sell = apply_risk_policy(
        predicted_action="SELL",
        probabilities={"BUY": 0.3, "SELL": 0.4, "HOLD": 0.3},
        cash=Decimal("15"),
        held_quantity=None,
        fee=Decimal("0.02"),
    )
    assert position_agnostic_sell.action == "SELL"
    assert low_conf_agnostic_sell.action == "HOLD"


def test_train_model_with_rolling_window_is_compatible(tmp_path, monkeypatch):
    import joblib
    from dataset_compatibility import check_logistic_compatibility
    from ml_store import artifact_path

    dataset = ml_fixture()
    monkeypatch.setattr(ml_agent, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setenv("QUANTLAB_MODEL_DIR", str(tmp_path / "models"))
    metadata = train_model(symbol="AAPL", training_window_sessions=30)
    assert metadata["training"]["rows"] == 30
    assert metadata["training"]["training_window_sessions"] == 30
    loaded_meta, model = load_model(metadata["model_id"])
    payload = joblib.load(artifact_path(metadata["model_id"]))
    compat = check_logistic_compatibility(
        metadata=loaded_meta,
        model=model,
        payload=payload,
        inference_dataset=dataset,
    )
    assert compat["compatible"] is True


def test_features_reject_missing_market_observation():
    dataset = ml_fixture()
    broken_rows = [dict(row) for row in dataset.rows]
    broken_prices = dict(broken_rows[25]["prices"])
    broken_prices.pop("AAPL")
    broken_rows[25]["prices"] = broken_prices
    broken = TemporalDataset(broken_rows, dataset.events, dataset.metadata, dataset.symbols)

    try:
        feature_vector_for_observation(broken, "AAPL", 30)
    except ValueError as exc:
        assert "Faltan precio o volumen" in str(exc)
    else:
        raise AssertionError("Los datos incompletos deben rechazarse.")


def test_ml_backtest_preserves_accounting_invariants(tmp_path, monkeypatch):
    dataset = ml_fixture()
    monkeypatch.setattr(ml_agent, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setenv("QUANTLAB_MODEL_DIR", str(tmp_path / "models"))
    metadata = train_model(symbol="AAPL")
    _, model = load_model(metadata["model_id"])
    monkeypatch.setattr(ml_backtest, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setattr(ml_backtest, "load_model", lambda model_id: (metadata, model))

    result = ml_backtest.run_ml_backtest(model_id=metadata["model_id"], evaluation_period="test", initial_cash="15")
    metrics = result["metrics"]
    assert result["mode"] == "PAPER_ONLY"
    assert all(item["observed_through"] < item["date"] for item in result["decisions"])
    assert all(trade["quantity"] > 0 for trade in result["trades"])
    assert metrics["cash"] >= 0
    assert metrics["equity"] >= 0
    assert abs(metrics["pnl"] - metrics["realized_pnl"] - metrics["unrealized_pnl"]) < 1e-7
