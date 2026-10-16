from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

import main
import ml_learning
import ml_memory
from fastapi.testclient import TestClient
from ml_evaluation_store import evaluate_forecast, save_forecast
from ml_features import FEATURE_NAMES


def _configure(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "evaluations.sqlite3"))
    monkeypatch.setenv("QUANTLAB_ML_MEMORY_DB", str(tmp_path / "memory.sqlite3"))
    monkeypatch.setenv("QUANTLAB_CHALLENGER_DIR", str(tmp_path / "challengers"))


def _forecast(index: int, *, evaluation_period: str = "validation", test_examined: bool = False) -> dict[str, object]:
    observed = date(2024, 1, 2) + timedelta(days=index * 2)
    target = observed + timedelta(days=1)
    features = {name: round((index + 1) * (position + 1) / 1000, 8) for position, name in enumerate(FEATURE_NAMES)}
    action = ("BUY", "SELL", "HOLD")[index % 3]
    return {
        "forecast_id": None,
        "model_id": "champion-fixture",
        "model_version": "logistic-regression-v1",
        "dataset_id": "dataset-memory-fixture",
        "dataset_sha256": "memory-fixture-sha",
        "symbol": "AAPL",
        "observation_date": observed.isoformat(),
        "observed_through": observed.isoformat(),
        "target_date": target.isoformat(),
        "predicted_action": action,
        "original_prediction": action,
        "risk_action": "HOLD" if index % 5 == 0 else action,
        "decision_action": "HOLD" if index % 5 == 0 else action,
        "confidence": 0.6,
        "features": features,
        "point_in_time_safe": False,
        "point_in_time_status": "as_of_bounded_not_proven",
        "evaluation_policy": {"evaluation_period": evaluation_period, "test_previously_examined": test_examined},
        "prospective": True,
    }


def _populate(tmp_path, monkeypatch, count: int = 36, test_rows: int = 0):
    _configure(tmp_path, monkeypatch)
    for index in range(count):
        test_row = index >= count - test_rows
        payload = _forecast(index, evaluation_period="test" if test_row else "validation", test_examined=test_row)
        stored = save_forecast(payload)
        evaluate_forecast(stored["forecast_id"], {
            "evaluated_at_utc": f"2025-01-{(index % 28) + 1:02d}T00:00:00+00:00",
            "actual_label": ("BUY", "SELL", "HOLD")[(index + 1) % 3],
            "actual_forward_return": -0.01 if index % 7 == 0 else 0.01,
            "correct": index % 3 == 2,
            "financial_result": {"return_pct": -0.2 if index % 7 == 0 else 0.3, "fees": 0.04, "slippage_pct": 0.05},
        })
    pending = save_forecast(_forecast(count + 1))
    return ml_memory.sync_forecasts(), pending


def test_memory_sync_preserves_original_prediction_and_persists_outcomes(tmp_path, monkeypatch):
    synchronization, pending = _populate(tmp_path, monkeypatch, count=6)

    assert synchronization["inserted"] == 7
    records = ml_memory.list_experiences()
    evaluated = [item for item in records if item["status"] == "evaluated"]
    waiting = ml_memory.get_experience(next(item["experience_id"] for item in records if item["status"] == "pending"))
    pending_record = next(item for item in records if item["forecast_id"] == pending["forecast_id"])
    assert pending_record["original_prediction"] == "SELL"
    assert len(evaluated) == 6
    assert waiting["actual_label"] is None
    assert ml_memory.memory_stats()["pending"] == 1

    diagnostic = ml_memory.diagnose_experiences()
    assert diagnostic["classification_errors"] > 0
    assert diagnostic["outcome_types"]["correct_prediction_negative_financial"] >= 0
    assert diagnostic["financial"]["fees_total"] == pytest.approx(0.24)


def test_memory_sync_updates_only_outcome_and_rejects_immutable_changes(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)
    stored = save_forecast(_forecast(1))
    ml_memory.sync_forecasts()
    evaluate_forecast(stored["forecast_id"], {"actual_label": "SELL", "correct": False, "actual_forward_return": -0.01})
    result = ml_memory.sync_forecasts()
    record = ml_memory.list_experiences()[0]
    assert result["updated"] == 1
    assert record["original_prediction"] == "SELL"
    assert record["actual_label"] == "SELL"

    changed = ml_memory._experience_from_forecast({**stored, "original_prediction": "BUY"})
    with pytest.raises(ml_memory.MemoryConflictError):
        ml_memory.save_experience(changed)


def test_challenger_training_excludes_pending_and_examined_test_rows(tmp_path, monkeypatch):
    _populate(tmp_path, monkeypatch, count=40, test_rows=2)
    candidate = ml_learning.train_challenger(symbol="AAPL", min_samples=30, random_state=42)

    assert candidate["model_role"] == "CHALLENGER"
    assert candidate["lifecycle"] == "SHADOW"
    assert candidate["training"]["test_rows_excluded"] == 2
    assert candidate["training"]["rows"] >= 30
    assert candidate["test"]["rows"] == 0
    assert Path(candidate["registry"]["artifact_path"]).is_file()
    assert ml_memory.get_model_version(candidate["model_id"])["role"] == "CHALLENGER"


def test_challenger_training_rejects_insufficient_or_future_experiences(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)
    for index in range(29):
        payload = save_forecast(_forecast(index))
        evaluate_forecast(payload["forecast_id"], {"actual_label": "BUY", "correct": True, "actual_forward_return": 0.01})
    ml_memory.sync_forecasts()
    with pytest.raises(ml_learning.LearningDataError, match="suficientes"):
        ml_learning.train_challenger(symbol="AAPL")
    with pytest.raises(ml_learning.LearningDataError, match="prueba final"):
        ml_learning.compare_champion_challenger(challenger_id="does-not-matter", evaluation_period="test")


def test_model_registry_is_reproducible_and_rollback_is_explicit(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)
    artifact = tmp_path / "candidate.joblib"
    artifact.write_bytes(b"fixture-model")
    metadata = {
        "model_id": "candidate-fixture-1",
        "model_version": "candidate-v1",
        "symbol": "AAPL",
        "dataset_id": "dataset-1",
        "dataset_sha256": "sha-1",
        "validation": {"accuracy": 0.5},
        "test": {"reserved_for_final_evaluation": True},
        "random_state": 42,
    }
    first = ml_memory.register_model_version(metadata, role="CHALLENGER", lifecycle="SHADOW", artifact=artifact)
    same = ml_memory.register_model_version(metadata, role="CHALLENGER", lifecycle="SHADOW", artifact=artifact)
    promoted = ml_learning.promote_challenger(first["model_id"])
    rolled_back = ml_learning.rollback_version(first["model_id"])

    assert first["model_id"] == same["model_id"]
    assert promoted["lifecycle"] == "PROMOTED_PENDING_DEPLOYMENT"
    assert rolled_back["lifecycle"] == "ROLLED_BACK"
    assert len(ml_memory.list_model_versions(role="CHALLENGER")) == 1


def test_memory_and_version_api_do_not_replace_existing_agent_contract(tmp_path, monkeypatch):
    _configure(tmp_path, monkeypatch)
    client = TestClient(main.app)
    memory = client.get("/api/agents/memory")
    versions = client.get("/api/agents/versions")
    health = client.get("/api/health")

    assert memory.status_code == 200
    assert versions.status_code == 200
    assert health.status_code == 200
    assert health.json()["mode"] == "PAPER_ONLY"
    assert versions.json()["policy"]["champion_automatic_replacement"] is False
