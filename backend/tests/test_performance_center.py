from __future__ import annotations

from performance_center import build_performance_center


def _portfolio():
    return {
        "portfolio_id": "ml-only",
        "display_name": "ML_ONLY",
        "portfolio_type": "baseline",
        "policy_version": "ml-agent-canonical-v1",
        "status": "ACTIVE",
        "initial_cash": "15.00",
        "cash": "14.00",
    }


def test_performance_center_does_not_duplicate_operations_or_invent_chart_points():
    operation = {
        "operation_id": "operation-1",
        "session": "2026-01-02",
        "symbol": "AAPL",
        "side": "BUY",
        "quantity": "0.1",
        "execution_price": "9.98",
        "fee": "0.02",
        "slippage_cost": "0.01",
    }
    result = build_performance_center(
        portfolios=[_portfolio()],
        snapshots={"ml-only": [{"session": "2026-01-02", "cash": "14.00", "positions_value": "1.00", "equity": "15.00", "realized_pnl": "0", "unrealized_pnl": "0", "total_fees": "0.02"}]},
        operations={"ml-only": [operation, dict(operation)]},
        orders={"ml-only": [{"order_id": "order-1"}]},
        positions={"ml-only": [{"symbol": "AAPL", "quantity": "0.1", "cost_basis": "1.00"}]},
        evaluations=[],
        forecasts=[],
        decisions=[],
    )

    report = result["portfolios"][0]
    assert report["operation_count"] == 1
    assert report["buy_count"] == 1
    assert report["order_count"] == 1
    assert len(report["equity_history"]) == 1
    assert report["data_status"] == "insufficient_data"
    assert report["current_equity"] == 15.0


def test_performance_center_separates_directional_accuracy_from_financial_result():
    result = build_performance_center(
        portfolios=[{**_portfolio(), "cash": "15.00"}],
        snapshots={"ml-only": [{"session": "2026-01-01", "cash": "15", "positions_value": "0", "equity": "15", "realized_pnl": "0", "unrealized_pnl": "0", "total_fees": "0"}, {"session": "2026-01-02", "cash": "15", "positions_value": "0", "equity": "15", "realized_pnl": "0", "unrealized_pnl": "0", "total_fees": "0"}]},
        operations={"ml-only": []},
        orders={"ml-only": []},
        positions={"ml-only": []},
        evaluations=[],
        forecasts=[
            {"symbol": "AAPL", "model_version": "fixture", "predicted_action": "BUY", "status": "evaluated", "evaluation": {"actual_label": "BUY", "correct": True, "financial_result": {"return_pct": 2.0}}},
            {"symbol": "MSFT", "model_version": "fixture", "predicted_action": "SELL", "status": "pending"},
        ],
        decisions=[{"symbol": "AAPL", "policy_version": "strict", "status": "pending", "outcome": None}],
    )

    ml = result["agents"]["ml_prospective"]
    assert ml["total"] == 2
    assert ml["evaluated"] == 1
    assert ml["accuracy"] == 1.0
    assert ml["majority_baseline"]["evaluated_samples"] == 1
    assert ml["financial_simulation"]["evaluated_with_financial_result"] == 1
    assert result["agents"]["multiagent_prospective"]["pending"] == 1


def test_backtest_summary_keeps_point_in_time_warning_and_sample_count():
    result = build_performance_center(
        portfolios=[], snapshots={}, operations={}, orders={}, positions={}, forecasts=[], decisions=[],
        evaluations=[{
            "evaluation_id": "evaluation-1",
            "symbol": "NVDA",
            "model_id": "model-1",
            "model_version": "fixture-v1",
            "evaluation_period": "test",
            "dataset_id": "dataset-1",
            "dataset_sha256": "sha-1",
            "metrics": {"return_pct": 4.0, "equity": 15.6, "total_fees": 0.02},
            "predictive_metrics": {
                "rows": 4,
                "accuracy": 0.5,
                "balanced_accuracy": 0.4,
                "f1_macro": 0.3,
                "actual_distribution": {"counts": {"BUY": 2, "SELL": 2}},
                "predicted_distribution": {"counts": {"BUY": 3, "SELL": 1}},
            },
            "evaluation_policy": {"point_in_time_safe": False, "point_in_time_status": "as_of_bounded_not_proven", "test_previously_examined": True},
        }],
    )

    backtest = result["agents"]["backtest"]
    assert backtest["sample_count"] == 4
    assert backtest["records"][0]["point_in_time_safe"] is False
    assert backtest["warnings"]
