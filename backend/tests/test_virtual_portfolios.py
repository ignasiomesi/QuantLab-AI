from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from types import SimpleNamespace

import pytest

import virtual_portfolios as portfolios
from virtual_portfolio_store import connection, list_orders, list_operations, list_positions


def _dataset():
    rows = []
    prices = ["10", "11", "12", "13", "14"]
    for index, value in enumerate(prices, start=1):
        rows.append({
            "date": f"2026-01-0{index}",
            "prices": {"AAPL": Decimal(value), "MSFT": Decimal("20"), "NVDA": Decimal("30")},
            "volumes": {"AAPL": Decimal("100"), "MSFT": Decimal("100"), "NVDA": Decimal("100")},
        })
    return SimpleNamespace(
        rows=rows,
        events=[
            {
                "id": "split-nvda-fixture",
                "symbol": "AAPL",
                "action_type": "split",
                "ex_date": "2026-01-03",
                "pay_date": None,
                "availability_date": "2026-01-02",
                "split_from": "1",
                "split_to": "10",
                "cash_amount": None,
            },
            {
                "id": "dividend-aapl-fixture",
                "symbol": "AAPL",
                "action_type": "cash_dividend",
                "ex_date": "2026-01-04",
                "pay_date": "2026-01-05",
                "availability_date": "2026-01-03",
                "split_from": None,
                "split_to": None,
                "cash_amount": "0.50",
                "currency_code": "USD",
            },
        ],
        metadata={
            "dataset_id": "fixture-raw-actions",
            "sha256": "fixture-sha",
            "point_in_time_safe": False,
            "point_in_time_status": "as_of_bounded_not_proven",
        },
    )


def _models():
    return [
        {"model_id": "aapl-late", "role": "CHAMPION", "lifecycle": "ACTIVE", "symbol": "AAPL", "registered_at_utc": "2026-01-02T00:00:00+00:00", "model_version": "fixture", "artifact_sha256": "a", "metadata_sha256": "ma", "dataset_id": "fixture", "dataset_sha256": "fixture-sha"},
        {"model_id": "aapl-canonical", "role": "CHAMPION", "lifecycle": "ACTIVE", "symbol": "AAPL", "registered_at_utc": "2026-01-01T00:00:00+00:00", "model_version": "fixture", "artifact_sha256": "b", "metadata_sha256": "mb", "dataset_id": "fixture", "dataset_sha256": "fixture-sha"},
        {"model_id": "msft", "role": "CHAMPION", "lifecycle": "ACTIVE", "symbol": "MSFT", "registered_at_utc": "2026-01-01T00:00:00+00:00", "model_version": "fixture", "artifact_sha256": "c", "metadata_sha256": "mc", "dataset_id": "fixture", "dataset_sha256": "fixture-sha"},
        {"model_id": "nvda", "role": "CHAMPION", "lifecycle": "ACTIVE", "symbol": "NVDA", "registered_at_utc": "2026-01-01T00:00:00+00:00", "model_version": "fixture", "artifact_sha256": "d", "metadata_sha256": "md", "dataset_id": "fixture", "dataset_sha256": "fixture-sha"},
    ]


def _forecast(identifier: str, action: str, target: str, created: str):
    return {
        "forecast_id": identifier,
        "model_id": "aapl-canonical",
        "model_version": "fixture",
        "symbol": "AAPL",
        "created_at_utc": created,
        "observed_through": "2026-01-01",
        "target_date": target,
        "decision_action": action,
        "predicted_action": action,
        "dataset_id": "fixture-raw-actions",
        "dataset_sha256": "fixture-sha",
        "status": "pending",
    }


@pytest.fixture()
def isolated_portfolios(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_VIRTUAL_PORTFOLIO_DB", str(tmp_path / "virtual.sqlite3"))
    monkeypatch.setenv("QUANTLAB_ML_MEMORY_DB", str(tmp_path / "memory.sqlite3"))
    dataset = _dataset()
    monkeypatch.setattr(portfolios, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setattr(portfolios, "list_model_versions", lambda limit=500: _models())
    forecasts = [
        _forecast("buy-1", "BUY", "2026-01-02", "2026-01-01T20:00:00+00:00"),
        _forecast("sell-1", "SELL", "2026-01-05", "2026-01-02T20:00:00+00:00"),
        _forecast("hold-1", "HOLD", "2026-01-06", "2026-01-02T21:00:00+00:00"),
    ]
    monkeypatch.setattr(portfolios, "list_forecasts", lambda limit=1000: forecasts)
    return dataset


def _activate_and_make_decisions_eligible(portfolio_id: str):
    portfolios.initialize_portfolios()
    portfolios.activate_portfolio(portfolio_id)
    with connection(immediate=True) as con:
        con.execute("UPDATE virtual_portfolios SET activated_at_utc = ?, last_mark_session = ? WHERE portfolio_id = ?", ("2026-01-01T00:00:00+00:00", "2026-01-01", portfolio_id))


def test_initialization_is_independent_and_canonical_model_is_explicit(isolated_portfolios):
    result = portfolios.initialize_portfolios()
    assert result["created"] == 3
    assert {item["display_name"] for item in result["portfolios"]} == {"ML_ONLY", "MULTIAGENT_STRICT", "MULTIAGENT_PARTIAL"}
    ml = next(item for item in result["portfolios"] if item["portfolio_id"] == "ml-only")
    assert ml["status"] == "INACTIVE"
    assert ml["configuration"]["canonical_models"]["AAPL"]["model_id"] == "aapl-canonical"
    assert result["stats"]["orders"] == 0


def test_buy_split_dividend_sell_and_accounting_invariants(isolated_portfolios):
    _activate_and_make_decisions_eligible("ml-only")
    queued = portfolios.queue_decisions("ml-only", ["buy-1"])
    assert queued["orders"][0]["status"] == "pending"
    settled = portfolios.settle_portfolio("ml-only")
    position = settled["positions"][0]
    assert position["symbol"] == "AAPL"
    assert position["quantity"] > 0
    assert position["quantity"] == pytest.approx(float(Decimal("5") / Decimal("11.0055") * Decimal("10")), rel=1e-6)
    assert settled["metrics"]["cash"] >= 0
    assert settled["metrics"]["dividend_income"] > 0
    assert settled["metrics"]["equity"] >= 0
    assert list_operations("ml-only")

    portfolios.queue_decisions("ml-only", ["sell-1"])
    final = portfolios.settle_portfolio("ml-only")
    assert final["positions"] == []
    assert final["metrics"]["realized_pnl"] != 0
    assert final["metrics"]["total_fees"] == pytest.approx(0.04, abs=1e-8)
    assert final["metrics"]["cash"] >= 0
    assert all(float(row["quantity"]) > 0 for row in list_operations("ml-only"))


def test_pending_orders_are_future_only_and_idempotent(isolated_portfolios):
    _activate_and_make_decisions_eligible("ml-only")
    first = portfolios.queue_decisions("ml-only", ["hold-1"])
    second = portfolios.queue_decisions("ml-only", ["hold-1"])
    assert first["orders"][0]["status"] == "skipped"
    assert second["orders"][0]["order_id"] == first["orders"][0]["order_id"]
    assert not list_operations("ml-only")


def test_portfolios_do_not_share_cash_or_positions(isolated_portfolios):
    portfolios.initialize_portfolios()
    for portfolio_id in ("ml-only", "multiagent-strict", "multiagent-partial"):
        portfolios.activate_portfolio(portfolio_id)
    details = [portfolios.portfolio_details(item) for item in ("ml-only", "multiagent-strict", "multiagent-partial")]
    assert all(item["metrics"]["initial_cash"] == 15.0 for item in details)
    assert all(item["metrics"]["cash"] == 15.0 for item in details)
    assert all(not item["positions"] for item in details)


def test_pause_blocks_settlement_without_changing_decision_source(isolated_portfolios):
    _activate_and_make_decisions_eligible("ml-only")
    portfolios.queue_decisions("ml-only", ["buy-1"])
    portfolios.pause_portfolio("ml-only")
    with pytest.raises(ValueError, match="ACTIVE"):
        portfolios.settle_portfolio("ml-only")
    assert list_orders("ml-only")[0]["status"] == "pending"
    assert not list_operations("ml-only")


def test_stale_snapshot_rejects_order_without_touching_cash(isolated_portfolios):
    _activate_and_make_decisions_eligible("ml-only")
    portfolios.queue_decisions("ml-only", ["buy-1"])
    isolated_portfolios.metadata["stale"] = True
    result = portfolios.settle_portfolio("ml-only")
    order = result["orders"][0]
    assert order["status"] == "rejected"
    assert order["rejection_code"] == "stale_market_data"
    assert result["metrics"]["cash"] == pytest.approx(15.0)
    assert not list_operations("ml-only")


def test_position_risk_exit_triggers_stop_loss_without_lookahead(isolated_portfolios):
    _activate_and_make_decisions_eligible("ml-only")
    # Latest confirmed close for AAPL in fixture is 14 (2026-01-05); average_cost 15.0 -> -6.67% <= -5% stop_loss.
    with connection(immediate=True) as con:
        con.execute(
            "INSERT INTO virtual_positions(portfolio_id, symbol, quantity, cost_basis, dividends_received, updated_at_utc) "
            "VALUES ('ml-only', 'AAPL', '0.30', '4.50', '0', '2026-01-02T00:00:00+00:00')"
        )
    first = portfolios.evaluate_position_risk_exits("ml-only", latest_session="2026-01-05")
    second = portfolios.evaluate_position_risk_exits("ml-only", latest_session="2026-01-05")
    assert len(first["orders"]) == 1
    order = first["orders"][0]
    assert order["decision_source"] == "risk_exit_policy"
    assert order["action"] == "SELL"
    assert order["status"] == "pending"
    assert order["observation_session"] == "2026-01-05"
    assert order["target_session"] == "2026-01-06"
    assert order["risk"]["trigger"] == "stop_loss"
    assert second["orders"] == []


def test_position_risk_exit_triggers_take_profit_without_lookahead(isolated_portfolios):
    _activate_and_make_decisions_eligible("ml-only")
    # Latest confirmed close for AAPL in fixture is 14 (2026-01-05); average_cost 12.0 -> +16.67% >= +10% take_profit.
    with connection(immediate=True) as con:
        con.execute(
            "INSERT INTO virtual_positions(portfolio_id, symbol, quantity, cost_basis, dividends_received, updated_at_utc) "
            "VALUES ('ml-only', 'AAPL', '0.30', '3.60', '0', '2026-01-02T00:00:00+00:00')"
        )
    result = portfolios.evaluate_position_risk_exits("ml-only", latest_session="2026-01-05")
    assert len(result["orders"]) == 1
    order = result["orders"][0]
    assert order["decision_source"] == "risk_exit_policy"
    assert order["action"] == "SELL"
    assert order["status"] == "pending"
    assert order["observation_session"] == "2026-01-05"
    assert order["target_session"] == "2026-01-06"
    assert order["risk"]["trigger"] == "take_profit"
