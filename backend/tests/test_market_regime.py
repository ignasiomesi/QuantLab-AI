from __future__ import annotations

from copy import deepcopy
from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from market_regime import (
    FEATURE_NAMES,
    analyze_market_regime,
    build_feature_observations,
    split_observations_by_period,
    train_market_regime,
)
from market_regime_store import get_analysis, list_analyses, save_analysis
from multiagent_contract import agent_catalog


def _business_days(count: int) -> list[date]:
    result: list[date] = []
    current = date(2024, 1, 2)
    while len(result) < count:
        if current.weekday() < 5:
            result.append(current)
        current += timedelta(days=1)
    return result


def _fixture_dataset() -> SimpleNamespace:
    days = _business_days(150)
    rows = []
    for index, current in enumerate(days):
        prices = {}
        volumes = {}
        for symbol, offset in (("AAPL", 0.0), ("MSFT", 4.0), ("NVDA", 8.0)):
            if symbol == "NVDA":
                raw_base = 900.0 + index * 1.5 if index < 45 else 96.6 if index == 45 else 96.75 + (4.0 if index % 2 else -3.5)
            elif index < 45:
                raw_base = 100.0 + index * 0.4 + offset
            else:
                raw_base = 118.0 + offset + (5.0 if index % 2 else -4.5)
            prices[symbol] = raw_base
            volumes[symbol] = 1000.0 + (5000.0 if index >= 45 and index % 2 == 0 else 0.0) + index
        rows.append({"date": current.isoformat(), "prices": prices, "volumes": volumes})
    split_day = days[45].isoformat()
    metadata = {
        "dataset_id": "fixture-market-regime-2024",
        "dataset_version": "fixture-1",
        "sha256": "fixture-sha256-market-regime",
        "provider": "fixture-only",
        "point_in_time_safe": False,
        "point_in_time_status": "as_of_bounded_not_proven",
        "point_in_time_warning": "Fixture ficticio; no demuestra point-in-time.",
    }
    return SimpleNamespace(
        rows=rows,
        events=[{
            "id": "nvda-split-fixture",
            "symbol": "NVDA",
            "action_type": "split",
            "ex_date": split_day,
            "availability_date": days[44].isoformat(),
            "split_from": "1",
            "split_to": "10",
        }],
        metadata=metadata,
        symbols={"AAPL": "XNAS:AAPL", "MSFT": "XNAS:MSFT", "NVDA": "XNAS:NVDA"},
    )


def test_features_use_raw_prices_without_false_split_jump():
    dataset = _fixture_dataset()
    observations = build_feature_observations(dataset)
    split_day = dataset.events[0]["ex_date"]
    nvda = next(item for item in observations if item["symbol"] == "NVDA" and item["observed_through"] == split_day)

    assert abs(nvda["features"]["return_1d"]) < 1e-9
    assert nvda["corporate_action_adjusted"] is True
    assert "split_adjusted" in nvda["warnings"]


def test_observations_are_temporal_and_split_by_development_validation_test():
    dataset = _fixture_dataset()
    observations = build_feature_observations(dataset)
    split = split_observations_by_period(observations, dataset.rows)

    assert set(split) == {"development", "validation", "test"}
    assert all(str(item["observed_through"]) <= str(dataset.rows[-1]["date"]) for item in observations)
    assert max(str(item["observed_through"]) for item in split["development"]) < min(str(item["observed_through"]) for item in split["validation"])
    assert max(str(item["observed_through"]) for item in split["validation"]) < min(str(item["observed_through"]) for item in split["test"])


def test_future_rows_do_not_change_past_features():
    dataset = _fixture_dataset()
    cutoff = dataset.rows[70]["date"]
    baseline = [item for item in build_feature_observations(dataset, end_date=cutoff) if item["observed_through"] == cutoff]
    changed = deepcopy(dataset)
    for row in changed.rows[71:]:
        for symbol in changed.symbols:
            row["prices"][symbol] = 999999.0
            row["volumes"][symbol] = 1.0
    altered = [item for item in build_feature_observations(changed, end_date=cutoff) if item["observed_through"] == cutoff]

    assert baseline == altered


def test_training_is_reproducible_and_uses_development_only(tmp_path):
    dataset = _fixture_dataset()
    first = train_market_regime(dataset=dataset, model_dir=tmp_path)
    second = train_market_regime(dataset=dataset, model_dir=tmp_path)

    assert first["model_id"] == second["model_id"]
    assert first["dataset_sha256"] == dataset.metadata["sha256"]
    assert first["training"]["uses_only_development"] is True
    assert first["validation"]["used_for_training"] is False
    assert first["test"]["reserved_for_final_evaluation"] is True
    assert first["feature_schema"]["names"] == list(FEATURE_NAMES)
    assert first["artifact_sha256"] == second["artifact_sha256"]
    assert sum(profile["development_observations"] > 0 for profile in first["training"]["cluster_profiles"]) >= 2


def test_regime_inference_is_descriptive_and_does_not_use_future(tmp_path):
    dataset = _fixture_dataset()
    metadata = train_market_regime(dataset=dataset, model_dir=tmp_path)
    result = analyze_market_regime(symbol="AAPL", decision_date=dataset.rows[100]["date"], dataset=dataset, model_id=metadata["model_id"], model_dir=tmp_path)

    assert result["implementation"] == "unsupervised_ml"
    assert result["regime"]["label"].startswith("REGIME_")
    assert result["predictive"] is False
    assert result["trading_recommendation"] is None
    assert result["temporal_integrity"]["future_data_used"] is False
    assert result["temporal_integrity"]["features_observed_through"] <= dataset.rows[100]["date"]
    assert result["uncertainty_measures"]["calibrated"] is False


def test_regime_inference_can_use_explicit_coordination_cutoff(tmp_path):
    dataset = _fixture_dataset()
    metadata = train_market_regime(dataset=dataset, model_dir=tmp_path)
    cutoff = "2026-10-13T21:21:00+00:00"
    result = analyze_market_regime(
        symbol="AAPL",
        decision_date=dataset.rows[-1]["date"],
        decision_timestamp_utc=cutoff,
        dataset=dataset,
        model_id=metadata["model_id"],
        model_dir=tmp_path,
    )
    assert result["decision_timestamp_utc"] == cutoff


def test_missing_current_observation_abstains(tmp_path):
    dataset = _fixture_dataset()
    metadata = train_market_regime(dataset=dataset, model_dir=tmp_path)
    dataset.rows[-1]["volumes"]["MSFT"] = None
    result = analyze_market_regime(symbol="MSFT", decision_date=dataset.rows[-1]["date"], dataset=dataset, model_id=metadata["model_id"], model_dir=tmp_path)

    assert result["abstained"] is True
    assert result["regime"] is None
    assert "suficientes" in result["abstention_reason"] or "faltantes" in " ".join(result["warnings"])


def test_tampered_model_artifact_causes_safe_abstention(tmp_path):
    dataset = _fixture_dataset()
    metadata = train_market_regime(dataset=dataset, model_dir=tmp_path)
    artifact = tmp_path / metadata["model_id"] / "model.joblib"
    artifact.write_bytes(artifact.read_bytes() + b"tamper")

    result = analyze_market_regime(symbol="AAPL", dataset=dataset, model_id=metadata["model_id"], model_dir=tmp_path)

    assert result["abstained"] is True
    assert "hash" in result["abstention_reason"]


def test_persistence_is_idempotent_and_append_only(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_REGIME_DB", str(tmp_path / "market-regime.sqlite3"))
    dataset = _fixture_dataset()
    metadata = train_market_regime(dataset=dataset, model_dir=tmp_path / "models")
    result = analyze_market_regime(symbol="NVDA", dataset=dataset, model_id=metadata["model_id"], model_dir=tmp_path / "models")

    first, inserted = save_analysis(result)
    second, inserted_again = save_analysis(result)

    assert inserted is True
    assert inserted_again is False
    assert first["analysis_id"] == second["analysis_id"]
    assert get_analysis(result["analysis_id"]) is not None
    assert len(list_analyses(symbol="NVDA")) == 1


def test_multiagent_contract_keeps_roles_distinct():
    catalog = agent_catalog()
    by_id = {item["agent_id"]: item for item in catalog["agents"]}

    assert by_id["quantitative-ml"]["output_type"] == "BUY_SELL_HOLD_prediction"
    assert by_id["news-finbert"]["predictive"] is False
    assert by_id["market-regime"]["output_type"] == "unsupervised_regime_and_uncertainty"
    assert catalog["coordination_policy"]["implemented"] is True
    assert catalog["coordinator"]["mode"] == "PAPER_COORDINATION"
