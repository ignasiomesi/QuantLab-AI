from decimal import Decimal
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from accounting import AccountingIntegrityError, calculate_accounting


def snapshot(equity: str) -> dict[str, object]:
    return {"equity": equity}


def trade(side: str, quantity: str, price: str, fee: str, identifier: int) -> dict[str, object]:
    return {
        "id": identifier,
        "symbol": "TEST",
        "side": side,
        "quantity": quantity,
        "price": price,
        "fee": fee,
    }


def test_buy_and_sell_include_commissions_once():
    result = calculate_accounting(
        initial_cash="200",
        cash="218.5",
        positions={},
        prices={},
        trades=[
            trade("BUY", "10", "10", "1", 1),
            trade("SELL", "10", "12", "0.5", 2),
        ],
        snapshots=[snapshot("200"), snapshot("218.5")],
    )

    assert result.realized_pnl == Decimal("18.5")
    assert result.unrealized_pnl == Decimal("0")
    assert result.pnl == Decimal("18.5")
    assert result.total_fees == Decimal("1.5")


def test_equity_and_unrealized_pnl_for_open_position():
    result = calculate_accounting(
        initial_cash="100",
        cash="59.8",
        positions={"TEST": "4"},
        prices={"TEST": "12"},
        trades=[trade("BUY", "4", "10", "0.2", 1)],
        snapshots=[snapshot("100"), snapshot("107.8")],
    )

    assert result.positions_value == Decimal("48")
    assert result.equity == Decimal("107.8")
    assert result.realized_pnl == Decimal("0")
    assert result.unrealized_pnl == Decimal("7.8")
    assert result.return_pct == Decimal("7.8")


def test_partial_sale_preserves_weighted_average_cost():
    result = calculate_accounting(
        initial_cash="200",
        cash="146.5",
        positions={"TEST": "6"},
        prices={"TEST": "13"},
        trades=[
            trade("BUY", "10", "10", "1", 1),
            trade("SELL", "4", "12", "0.5", 2),
        ],
        snapshots=[snapshot("200"), snapshot("224.5")],
    )

    assert result.cost_basis["TEST"] == Decimal("60.6")
    assert result.average_cost["TEST"] == Decimal("10.1")
    assert result.realized_pnl == Decimal("7.1")
    assert result.unrealized_pnl == Decimal("17.4")
    assert result.pnl == result.realized_pnl + result.unrealized_pnl


def test_maximum_drawdown_uses_peak_before_the_decline():
    result = calculate_accounting(
        initial_cash="100",
        cash="105",
        positions={},
        prices={},
        trades=[],
        snapshots=[snapshot("100"), snapshot("110"), snapshot("90"), snapshot("105")],
    )

    assert result.max_drawdown_value == Decimal("20")
    assert result.max_drawdown_pct == Decimal("18.18181818181818181818181818")
    assert result.peak_equity == Decimal("110")


def test_rejects_negative_or_oversold_positions():
    with pytest.raises(AccountingIntegrityError, match="superior"):
        calculate_accounting(
            initial_cash="100",
            cash="100",
            positions={},
            prices={},
            trades=[
                trade("BUY", "1", "10", "0", 1),
                trade("SELL", "2", "12", "0", 2),
            ],
            snapshots=[snapshot("100")],
        )

    with pytest.raises(AccountingIntegrityError, match="negativa"):
        calculate_accounting(
            initial_cash="100",
            cash="100",
            positions={"TEST": "-1"},
            prices={"TEST": "10"},
            trades=[],
            snapshots=[snapshot("100")],
        )


def test_multiple_operations_reconcile_equity_and_pnl():
    result = calculate_accounting(
        initial_cash="1000",
        cash="728.25",
        positions={"TEST": "35"},
        prices={"TEST": "15"},
        trades=[
            trade("BUY", "50", "10", "1", 1),
            trade("SELL", "25", "14", "0.5", 2),
            trade("BUY", "10", "12", "0.25", 3),
        ],
        snapshots=[snapshot("1000"), snapshot("999"), snapshot("1198.5"), snapshot("1253.25")],
    )

    assert result.equity == result.cash + result.positions_value
    assert result.pnl == result.realized_pnl + result.unrealized_pnl
    assert result.total_fees == Decimal("1.75")
    assert result.cost_basis["TEST"] == Decimal("370.75")
