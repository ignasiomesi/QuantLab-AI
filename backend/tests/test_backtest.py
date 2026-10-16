import pytest

from backtest import evaluation_periods, run_backtest
from market import synthetic_market_data


@pytest.mark.parametrize("strategy", ["buy_hold", "moving_average", "momentum"])
def test_all_lab_strategies_produce_reconciled_virtual_results(strategy):
    result = run_backtest(dataset="SYNTHETIC", symbol="NUBE", strategy=strategy, initial_cash="1000")
    metrics = result["metrics"]
    assert result["mode"] == "PAPER_ONLY"
    assert result["provenance"]["sha256"]
    assert metrics["equity"] == pytest.approx(metrics["cash"] + metrics["positions_value"])
    assert metrics["pnl"] == pytest.approx(metrics["realized_pnl"] + metrics["unrealized_pnl"])
    assert metrics["total_fees"] >= 0
    assert metrics["cash"] >= 0
    assert metrics["closed_trades"] <= metrics["trade_count"]
    assert all(trade["quantity"] > 0 for trade in result["trades"])
    assert all(decision["observed_through"] <= decision["date"] for decision in result["decisions"])


def test_compare_conditions_are_identical_and_result_is_reproducible():
    first = run_backtest(dataset="SYNTHETIC", symbol="NUBE", strategy="moving_average", initial_cash="1000")
    second = run_backtest(dataset="SYNTHETIC", symbol="NUBE", strategy="moving_average", initial_cash="1000")
    assert first["start_date"] == second["start_date"]
    assert first["end_date"] == second["end_date"]
    assert first["metrics"] == second["metrics"]
    assert first["trades"] == second["trades"]
    assert first["decisions"] == second["decisions"]


def test_invalid_historical_dataset_fails_without_fabricating_data(monkeypatch, tmp_path):
    monkeypatch.setenv("AI_INVEST_PRICE_CSV", str(tmp_path / "missing.csv"))
    with pytest.raises(ValueError, match="No existe"):
        run_backtest(dataset="HISTORICAL_CSV", symbol="AAPL", strategy="buy_hold")


def test_evaluation_periods_are_chronological_and_non_overlapping():
    rows = synthetic_market_data()
    periods = evaluation_periods(rows)

    assert [period["key"] for period in periods] == ["development", "validation", "test"]
    assert all(period["start_date"] <= period["end_date"] for period in periods)
    assert periods[0]["end_date"] < periods[1]["start_date"]
    assert periods[1]["end_date"] < periods[2]["start_date"]
    assert periods[0]["start_index"] == 1
    assert periods[-1]["end_index"] == len(rows) - 1


@pytest.mark.parametrize("period", ["development", "validation", "test"])
def test_backtest_period_uses_only_prior_session_for_each_decision(period):
    rows = synthetic_market_data()
    result = run_backtest(
        dataset="SYNTHETIC",
        symbol="NUBE",
        strategy="momentum",
        evaluation_period=period,
        initial_cash="1000",
    )
    index_by_date = {row["date"]: index for index, row in enumerate(rows)}
    assert result["evaluation_period"] == period
    assert result["start_date"] == next(item["start_date"] for item in evaluation_periods(rows) if item["key"] == period)
    for decision in result["decisions"]:
        assert index_by_date[decision["observed_through"]] == index_by_date[decision["date"]] - 1
