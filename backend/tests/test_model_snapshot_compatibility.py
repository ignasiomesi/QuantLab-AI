from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta

import joblib

import dataset_compatibility as compatibility
import ml_agent
from market_regime import _artifact_path, _model_root, train_market_regime
from ml_agent import load_model, train_model
from ml_store import artifact_path
from temporal_data import TemporalDataset

from test_ml_agent import ml_fixture
from test_market_regime import _fixture_dataset


def _with_bounds(dataset: TemporalDataset) -> TemporalDataset:
    metadata = dict(dataset.metadata)
    metadata["first_date"] = str(dataset.rows[0]["date"])
    metadata["last_date"] = str(dataset.rows[-1]["date"])
    metadata["history_start"] = metadata["first_date"]
    metadata["history_end"] = metadata["last_date"]
    return TemporalDataset(dataset.rows, dataset.events, metadata, dataset.symbols)


def _append_session(dataset: TemporalDataset) -> TemporalDataset:
    rows = [dict(row) for row in dataset.rows]
    last = date.fromisoformat(str(rows[-1]["date"]))
    next_day = last + timedelta(days=1)
    while next_day.weekday() >= 5:
        next_day += timedelta(days=1)
    rows.append({
        "date": next_day.isoformat(),
        "prices": {symbol: value for symbol, value in rows[-1]["prices"].items()},
        "volumes": {symbol: value for symbol, value in rows[-1]["volumes"].items()},
    })
    metadata = dict(dataset.metadata)
    metadata["dataset_id"] = str(metadata["dataset_id"]) + "-incremental"
    return _with_bounds(TemporalDataset(rows, list(dataset.events), metadata, dataset.symbols))


def _compatibility_fixture(tmp_path, monkeypatch):
    original = _with_bounds(ml_fixture(90))
    monkeypatch.setattr(ml_agent, "load_temporal_dataset", lambda: original)
    monkeypatch.setenv("QUANTLAB_MODEL_DIR", str(tmp_path / "models"))
    metadata = train_model(symbol="AAPL")
    model_metadata, model = load_model(metadata["model_id"])
    payload = joblib.load(artifact_path(metadata["model_id"]))
    monkeypatch.setattr(compatibility, "_load_training_dataset", lambda _metadata: original)
    return original, metadata, model_metadata, model, payload


def test_append_only_snapshot_is_compatible_and_same_snapshot_is_idempotent(tmp_path, monkeypatch):
    original, metadata, model_metadata, model, payload = _compatibility_fixture(tmp_path, monkeypatch)

    same = compatibility.check_logistic_compatibility(
        metadata=model_metadata, model=model, payload=payload, inference_dataset=original
    )
    appended = compatibility.check_logistic_compatibility(
        metadata=model_metadata, model=model, payload=payload, inference_dataset=_append_session(original)
    )

    assert same["status"] == "compatible"
    assert same["dataset_relation"] == "same_snapshot"
    assert appended["status"] == "compatible"
    assert appended["dataset_relation"] == "append_only_candidate"
    assert appended["checks"]["raw_training_inputs"]["match"] is True


def test_historical_bar_revision_is_rejected(tmp_path, monkeypatch):
    original, _, metadata, model, payload = _compatibility_fixture(tmp_path, monkeypatch)
    rows = [dict(row) for row in original.rows]
    rows[30] = dict(rows[30], prices={**rows[30]["prices"], "AAPL": rows[30]["prices"]["AAPL"] * 2})
    revised = _with_bounds(TemporalDataset(rows, list(original.events), dict(original.metadata), original.symbols))
    result = compatibility.check_logistic_compatibility(metadata=metadata, model=model, payload=payload, inference_dataset=revised)

    assert result["status"] == "incompatible"
    assert result["reason_code"] == "historical_revision"


def test_split_and_dividend_changes_are_rejected(tmp_path, monkeypatch):
    original, _, metadata, model, payload = _compatibility_fixture(tmp_path, monkeypatch)
    split = deepcopy(original.events[0])
    split["split_to"] = "2"
    changed_split = _with_bounds(TemporalDataset(list(original.rows), [split], dict(original.metadata), original.symbols))
    split_result = compatibility.check_logistic_compatibility(metadata=metadata, model=model, payload=payload, inference_dataset=changed_split)

    dividend = {
        "id": "fixture-dividend",
        "symbol": "AAPL",
        "action_type": "cash_dividend",
        "ex_date": original.rows[35]["date"],
        "pay_date": original.rows[36]["date"],
        "availability_date": original.rows[35]["date"],
        "cash_amount": "0.25",
        "currency_code": "USD",
        "split_from": None,
        "split_to": None,
    }
    changed_dividend = _with_bounds(TemporalDataset(list(original.rows), list(original.events) + [dividend], dict(original.metadata), original.symbols))
    dividend_result = compatibility.check_logistic_compatibility(metadata=metadata, model=model, payload=payload, inference_dataset=changed_dividend)

    assert split_result["status"] == "incompatible"
    assert dividend_result["status"] == "incompatible"
    assert split_result["reason_code"] == "historical_revision"
    assert dividend_result["reason_code"] == "historical_revision"


def test_feature_schema_and_scaler_changes_do_not_pass(tmp_path, monkeypatch):
    original, _, metadata, model, payload = _compatibility_fixture(tmp_path, monkeypatch)
    altered_metadata = deepcopy(metadata)
    altered_metadata["feature_schema"]["names"][0] = "future_leak_feature"
    schema_result = compatibility.check_logistic_compatibility(
        metadata=altered_metadata, model=model, payload=payload, inference_dataset=original
    )

    altered_model = deepcopy(model)
    altered_model.named_steps["scaler"].with_mean = False
    scaler_result = compatibility.check_logistic_compatibility(
        metadata=metadata, model=altered_model, payload=payload, inference_dataset=original
    )

    assert schema_result["status"] == "incompatible"
    assert schema_result["reason_code"] == "feature_schema_changed"
    assert scaler_result["status"] == "incompatible"
    assert scaler_result["reason_code"] == "preprocessing_configuration_changed"


def test_missing_model_metadata_is_not_demonstrable(tmp_path, monkeypatch):
    original, _, metadata, model, payload = _compatibility_fixture(tmp_path, monkeypatch)
    incomplete = dict(metadata)
    incomplete.pop("dataset_sha256")
    result = compatibility.check_logistic_compatibility(
        metadata=incomplete, model=model, payload=payload, inference_dataset=original
    )

    assert result["status"] == "not_demonstrable"
    assert result["reason_code"] == "missing_model_metadata"
    assert result["compatible"] is False


def test_gmm_accepts_append_only_snapshot_and_rejects_scaler_change(tmp_path, monkeypatch):
    original = _with_bounds(_fixture_dataset())
    monkeypatch.setattr(compatibility, "_load_training_dataset", lambda _metadata: original)
    metadata = train_market_regime(dataset=original, model_dir=tmp_path / "regime-models")
    root = _model_root(tmp_path / "regime-models")
    artifact = _artifact_path(metadata["model_id"], root)
    payload = joblib.load(artifact)

    compatible = compatibility.check_regime_compatibility(
        metadata=metadata,
        payload=payload,
        artifact_path=artifact,
        inference_dataset=_append_session(original),
    )
    payload["scaler"].with_std = False
    incompatible = compatibility.check_regime_compatibility(
        metadata=metadata,
        payload=payload,
        artifact_path=artifact,
        inference_dataset=original,
    )

    assert compatible["status"] == "compatible"
    assert incompatible["status"] == "incompatible"
    assert incompatible["reason_code"] == "feature_or_preprocessing_changed"
