from fastapi.testclient import TestClient
from types import SimpleNamespace

import lab_store
import main


def test_lab_api_catalog_compare_and_persistence(tmp_path, monkeypatch):
    monkeypatch.setattr(lab_store, "LAB_DB_PATH", tmp_path / "lab.sqlite3")
    client = TestClient(main.app)

    catalog = client.get("/api/lab/catalog")
    assert catalog.status_code == 200
    assert {item["key"] for item in catalog.json()["strategies"]} == {"buy_hold", "moving_average", "momentum"}
    temporal = next(item for item in catalog.json()["datasets"] if item["key"] == "HISTORICAL_RAW_PIT")
    assert temporal["point_in_time_safe"] is False

    response = client.post(
        "/api/lab/compare",
        json={"dataset": "SYNTHETIC", "symbol": "NUBE", "initial_cash": 1000},
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["experiments"]) == 3
    assert len(body["comparison"]) == 3
    for experiment in body["experiments"]:
        stored = client.get(f"/api/lab/experiments/{experiment['experiment_id']}")
        assert stored.status_code == 200
        assert stored.json() == experiment

    assert len(lab_store.list_experiments()) == 3


def test_agent_api_is_virtual_and_separate_from_lab_store(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "ml-evaluations.sqlite3"))
    # This catalog endpoint only needs a dataset object when the model carries
    # compatibility metadata.  Keep the test reproducible in a clean worktree
    # without copying the operational historical dataset.
    monkeypatch.setattr(main, "load_temporal_dataset", lambda: SimpleNamespace(metadata={}, rows=[]))
    metadata = {"model_id": "model-fixture-1", "symbol": "AAPL", "model_version": "logistic-regression-v1"}
    agent_result = {
        "mode": "PAPER_ONLY",
        "symbol": "AAPL",
        "strategy_name": "Agente ML v1",
        "metrics": {"equity": 15.2, "return_pct": 1.3, "max_drawdown_pct": 2.0, "trade_count": 2},
    }
    baseline = {
        "strategy_name": "Buy & Hold",
        "strategy": "buy_hold",
        "metrics": {"equity": 15.1, "return_pct": 0.7, "max_drawdown_pct": 1.0, "trade_count": 2},
    }
    monkeypatch.setattr(main, "available_models", lambda: [metadata])
    monkeypatch.setattr(main, "model_metadata", lambda model_id: metadata)
    monkeypatch.setattr(main, "train_model", lambda **kwargs: metadata)
    monkeypatch.setattr(main, "run_ml_backtest", lambda **kwargs: agent_result)
    monkeypatch.setattr(main, "save_evaluation", lambda result: {**result, "evaluation_id": "fixture-evaluation"})
    monkeypatch.setattr(main, "run_backtest", lambda **kwargs: baseline)
    client = TestClient(main.app)

    assert client.get("/api/agents/models").json()["models"] == [metadata]
    assert client.get("/api/agents/models/model-fixture-1").json() == metadata
    assert client.post("/api/agents/train", json={"symbol": "AAPL"}).status_code == 200
    run_response = client.post("/api/agents/run", json={"model_id": "model-fixture-1"})
    assert run_response.status_code == 200
    assert run_response.json()["mode"] == agent_result["mode"]
    assert run_response.json()["evaluation_id"]
    comparison = client.post("/api/agents/compare", json={"model_id": "model-fixture-1"})
    assert comparison.status_code == 200
    assert comparison.json()["conditions"]["persisted"] is True
