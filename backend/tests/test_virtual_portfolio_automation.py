from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

import virtual_portfolio_automation as automation
import virtual_portfolios as portfolios
from virtual_portfolio_store import connection, list_automation_cycles, list_orders


def _dataset():
    rows = [
        {"date": f"2026-01-0{index}", "prices": {"AAPL": Decimal(str(10 + index)), "MSFT": Decimal("20"), "NVDA": Decimal("30")}, "volumes": {"AAPL": Decimal("100"), "MSFT": Decimal("100"), "NVDA": Decimal("100")}}
        for index in range(1, 6)
    ]
    return SimpleNamespace(rows=rows, events=[], metadata={"dataset_id": "automation-fixture", "sha256": "automation-sha", "point_in_time_safe": False, "stale": False})


def _models():
    return [
        {"model_id": "aapl-model", "role": "CHAMPION", "lifecycle": "ACTIVE", "symbol": "AAPL", "registered_at_utc": "2026-01-01T00:00:00+00:00", "model_version": "fixture"},
        {"model_id": "msft-model", "role": "CHAMPION", "lifecycle": "ACTIVE", "symbol": "MSFT", "registered_at_utc": "2026-01-01T00:00:00+00:00", "model_version": "fixture"},
        {"model_id": "nvda-model", "role": "CHAMPION", "lifecycle": "ACTIVE", "symbol": "NVDA", "registered_at_utc": "2026-01-01T00:00:00+00:00", "model_version": "fixture"},
    ]


def _forecast(identifier: str, action: str = "BUY", created: str = "2026-01-05T20:00:00+00:00"):
    return {
        "forecast_id": identifier,
        "model_id": "aapl-model",
        "model_version": "fixture",
        "symbol": "AAPL",
        "created_at_utc": created,
        "observed_through": "2026-01-05",
        "target_date": "2026-01-06",
        "decision_action": action,
        "status": "pending",
        "dataset_id": "automation-fixture",
        "dataset_sha256": "automation-sha",
    }


@pytest.fixture()
def isolated(tmp_path, monkeypatch):
    dataset = _dataset()
    monkeypatch.setenv("QUANTLAB_VIRTUAL_PORTFOLIO_DB", str(tmp_path / "virtual.sqlite3"))
    monkeypatch.setenv("QUANTLAB_ML_MEMORY_DB", str(tmp_path / "memory.sqlite3"))
    monkeypatch.setattr(portfolios, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setattr(portfolios, "list_model_versions", lambda limit=500: _models())
    monkeypatch.setattr(portfolios, "list_decisions", lambda limit=1000: [])
    monkeypatch.setattr(portfolios, "list_forecasts", lambda limit=1000: [_forecast("prospective-buy")])
    monkeypatch.setattr(automation, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setattr(automation, "current_new_york_datetime", lambda: datetime(2026, 1, 5, 18, tzinfo=timezone.utc))
    monkeypatch.setattr("prospective.prospective_context", lambda _dataset: SimpleNamespace(target_date=date(2026, 1, 6), observation_date=date(2026, 1, 5)))
    monkeypatch.setattr(automation, "LOCK_PATH", tmp_path / "cycle.lock")
    portfolios.initialize_portfolios()
    portfolios.activate_portfolio("ml-only")
    with connection(immediate=True) as con:
        con.execute(
            "UPDATE virtual_portfolios SET activated_at_utc = ?, last_mark_session = ? WHERE portfolio_id = ?",
            ("2026-01-01T00:00:00+00:00", "2026-01-05", "ml-only"),
        )
    return dataset


def test_cycle_queues_only_active_post_activation_decisions_and_is_idempotent(isolated):
    first = automation.run_virtual_portfolio_cycle(run_upstream_cycles=False, mode="PAPER_ONLY")
    second = automation.run_virtual_portfolio_cycle(run_upstream_cycles=False, mode="PAPER_ONLY")

    assert first["status"] == "completed"
    assert first["result"]["orders_created"] == 1
    assert second["result"]["orders_created"] == 0
    orders = list_orders("ml-only")
    assert len(orders) == 1
    assert orders[0]["status"] == "pending"
    assert first["cycle_id"] != second["cycle_id"]
    assert len(list_automation_cycles()) == 2


def test_ambiguous_canonical_model_blocks_executable_decision(isolated, monkeypatch):
    monkeypatch.setattr(
        portfolios,
        "list_model_versions",
        lambda limit=500: _models() + [{**_models()[0], "model_id": "aapl-ambiguous", "registered_at_utc": "2026-01-02T00:00:00+00:00"}],
    )
    result = portfolios.autonomous_decision_candidates("ml-only", latest_session="2026-01-05", cutoff_utc=datetime(2026, 1, 5, 22, tzinfo=timezone.utc))
    assert result["eligible"] == []
    assert result["blocked"][0]["reason"] == "ambiguous_active_champions"
    assert list_orders("ml-only") == []


def test_pre_activation_decision_is_never_queued(isolated, monkeypatch):
    monkeypatch.setattr(portfolios, "list_forecasts", lambda limit=1000: [_forecast("historical-buy", created="2025-12-31T20:00:00+00:00")])
    result = portfolios.autonomous_decision_candidates("ml-only", latest_session="2026-01-05", cutoff_utc=datetime(2026, 1, 5, 22, tzinfo=timezone.utc))
    assert result["eligible"] == []
    assert result["blocked"][0]["reason"] == "decision_before_activation"
    assert list_orders("ml-only") == []


def test_activation_boundary_is_consistent_between_autonomous_and_queue(isolated, monkeypatch):
    at_activation = _forecast("at-activation-buy", created="2026-01-01T00:00:00+00:00")
    after_activation = _forecast("after-activation-buy", created="2026-01-01T00:00:01+00:00")
    monkeypatch.setattr(portfolios, "list_forecasts", lambda limit=1000: [at_activation, after_activation])

    candidates = portfolios.autonomous_decision_candidates(
        "ml-only",
        latest_session="2026-01-05",
        cutoff_utc=datetime(2026, 1, 5, 22, tzinfo=timezone.utc),
    )
    assert [item["decision_id"] for item in candidates["blocked"]] == ["at-activation-buy"]
    assert candidates["blocked"][0]["reason"] == "decision_before_activation"
    assert [item["decision_id"] for item in candidates["eligible"]] == ["after-activation-buy"]

    queued = portfolios.queue_decisions("ml-only", ["at-activation-buy", "after-activation-buy"])
    by_decision = {order["decision_id"]: order for order in queued["orders"]}
    assert by_decision["at-activation-buy"]["status"] == "rejected"
    assert by_decision["at-activation-buy"]["rejection_code"] == "decision_before_activation"
    assert by_decision["after-activation-buy"]["status"] == "pending"
    assert by_decision["after-activation-buy"]["rejection_code"] is None


def test_paused_portfolio_does_not_create_orders(isolated):
    portfolios.pause_portfolio("ml-only")
    result = automation.run_virtual_portfolio_cycle(run_upstream_cycles=False, mode="PAPER_ONLY")
    assert result["status"] == "completed"
    assert result["portfolios"]["ml-only"]["reason"] == "inactive_or_paused"
    assert list_orders("ml-only") == []


def test_hold_is_recorded_without_a_virtual_operation(isolated, monkeypatch):
    monkeypatch.setattr(portfolios, "list_forecasts", lambda limit=1000: [_forecast("prospective-hold", action="HOLD")])
    result = automation.run_virtual_portfolio_cycle(run_upstream_cycles=False, mode="PAPER_ONLY")
    assert result["result"]["orders_created"] == 1
    assert result["result"]["orders_skipped"] == 1
    assert list_orders("ml-only")[0]["status"] == "skipped"


def test_cycle_lock_rejects_concurrent_execution(isolated):
    with automation.process_lock():
        with pytest.raises(RuntimeError, match="otra ejecución"):
            with automation.process_lock():
                pass


def test_sell_signal_is_blocked_without_position_and_queued_with_open_position(isolated, monkeypatch):
    sell_forecast = _forecast("prospective-sell", action="SELL")
    monkeypatch.setattr(portfolios, "list_forecasts", lambda limit=1000: [sell_forecast])

    without_pos = portfolios.autonomous_decision_candidates(
        "ml-only",
        latest_session="2026-01-05",
        cutoff_utc=datetime(2026, 1, 5, 22, tzinfo=timezone.utc),
    )
    assert without_pos["eligible"] == []
    assert without_pos["blocked"] == [{"decision_id": "prospective-sell", "symbol": "AAPL", "reason": "no_open_position_for_sell"}]

    with connection(immediate=True) as con:
        con.execute(
            "INSERT INTO virtual_positions(portfolio_id, symbol, quantity, cost_basis, dividends_received, updated_at_utc) VALUES ('ml-only', 'AAPL', '0.25', '3.75', '0', '2026-01-05T00:00:00+00:00')"
        )

    with_pos = portfolios.autonomous_decision_candidates(
        "ml-only",
        latest_session="2026-01-05",
        cutoff_utc=datetime(2026, 1, 5, 22, tzinfo=timezone.utc),
    )
    assert [item["decision_id"] for item in with_pos["eligible"]] == ["prospective-sell"]
    assert with_pos["blocked"] == []
    queued = portfolios.queue_decisions("ml-only", ["prospective-sell"])
    assert queued["orders"][0]["action"] == "SELL"
    assert queued["orders"][0]["status"] == "pending"
