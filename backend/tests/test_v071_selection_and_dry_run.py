from __future__ import annotations

from datetime import date, datetime, timezone
from types import SimpleNamespace

import ml_memory
import virtual_portfolio_automation as automation
import virtual_portfolios as portfolios
from ml_evaluation_store import save_forecast_with_status
from virtual_portfolio_store import connection, list_orders


def test_forecast_status_distinguishes_new_from_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "evaluations.sqlite3"))
    payload = {
        "model_id": "fixture-model",
        "model_version": "fixture",
        "dataset_id": "fixture-dataset",
        "dataset_sha256": "fixture-sha",
        "symbol": "AAPL",
        "observation_date": "2026-01-05",
        "target_date": "2026-01-06",
        "predicted_action": "HOLD",
        "probabilities": {"BUY": 0.2, "SELL": 0.2, "HOLD": 0.6},
        "features": {"x": 1},
        "confidence": 0.6,
        "status": "pending",
    }
    first, created = save_forecast_with_status(payload)
    second, recovered = save_forecast_with_status(payload)
    assert created is True
    assert recovered is False
    assert first["forecast_id"] == second["forecast_id"]


def _dataset():
    return SimpleNamespace(
        rows=[
            {"date": f"2026-01-0{index}", "prices": {"AAPL": 10 + index, "MSFT": 20, "NVDA": 30}, "volumes": {"AAPL": 100, "MSFT": 100, "NVDA": 100}}
            for index in range(1, 6)
        ],
        events=[],
        metadata={"dataset_id": "dry-run", "sha256": "dry-run-sha", "point_in_time_safe": False, "stale": False},
    )


def test_dry_run_does_not_create_orders(tmp_path, monkeypatch):
    dataset = _dataset()
    monkeypatch.setenv("QUANTLAB_VIRTUAL_PORTFOLIO_DB", str(tmp_path / "virtual.sqlite3"))
    monkeypatch.setenv("QUANTLAB_ML_MEMORY_DB", str(tmp_path / "memory.sqlite3"))
    monkeypatch.setattr(portfolios, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setattr(automation, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setattr(portfolios, "list_model_versions", lambda limit=500: [
        {"model_id": f"{symbol.lower()}-model", "role": "CHAMPION", "lifecycle": "ACTIVE", "symbol": symbol, "registered_at_utc": "2026-01-01T00:00:00+00:00", "model_version": "fixture"}
        for symbol in ("AAPL", "MSFT", "NVDA")
    ])
    monkeypatch.setattr(portfolios, "list_forecasts", lambda limit=1000: [])
    monkeypatch.setattr(portfolios, "list_decisions", lambda limit=1000: [])
    monkeypatch.setattr(automation, "current_new_york_datetime", lambda: datetime(2026, 1, 5, 18, tzinfo=timezone.utc))
    monkeypatch.setattr("prospective.prospective_context", lambda _dataset: SimpleNamespace(target_date=date(2026, 1, 6), observation_date=date(2026, 1, 5)))
    monkeypatch.setattr(automation, "LOCK_PATH", tmp_path / "cycle.lock")
    portfolios.initialize_portfolios()
    portfolios.activate_portfolio("ml-only")
    audit = portfolios.audit_virtual_portfolios()
    assert audit["status"] == "ok"
    assert audit["issues"] == []
    result = automation.run_virtual_portfolio_cycle(run_upstream_cycles=False, mode="DRY_RUN")
    assert result["mode"] == "DRY_RUN"
    assert list_orders("ml-only") == []
    assert result["portfolios"]["ml-only"]["reason"] == "dry_run_no_ledger_mutation"


def test_manual_selection_is_persisted_as_additive_audit_record(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_MEMORY_DB", str(tmp_path / "memory.sqlite3"))
    monkeypatch.setattr(ml_memory, "get_model_version", lambda _model_id: {"model_id": "aapl-2", "symbol": "AAPL", "role": "CHAMPION", "lifecycle": "ACTIVE"})
    selection = ml_memory.select_manual_model(symbol="AAPL", model_id="aapl-2", reason="fixture")
    assert selection["model_id"] == "aapl-2"
    assert ml_memory.get_manual_model_selection("AAPL")["model_id"] == "aapl-2"
    assert len(ml_memory.list_manual_model_selections()) == 1
