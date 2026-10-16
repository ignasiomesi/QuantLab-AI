"""Contabilidad verificable para el simulador de dinero virtual.

Este módulo no conoce FastAPI ni SQLite. Reconstruye el coste de las posiciones
desde el ledger de operaciones y calcula el estado contable con ``Decimal`` para
evitar que los redondeos binarios de ``float`` alteren el resultado.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Mapping, Sequence


ZERO = Decimal("0")
EPSILON = Decimal("0.0000000001")
API_QUANTUM = Decimal("0.00000001")


class AccountingIntegrityError(ValueError):
    """Indica que el ledger no puede producir una cartera consistente."""


def as_decimal(value: object) -> Decimal:
    """Convierte valores SQLite/Python a Decimal sin pasar por float intermedio."""

    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _api_number(value: Decimal) -> float:
    return float(value.quantize(API_QUANTUM, rounding=ROUND_HALF_UP))


@dataclass(frozen=True)
class ReplayState:
    quantities: dict[str, Decimal]
    cost_basis: dict[str, Decimal]
    realized_pnl: Decimal
    total_fees: Decimal
    closed_trades: int
    winning_trades: int
    dividend_income: Decimal


@dataclass(frozen=True)
class AccountingMetrics:
    initial_cash: Decimal
    cash: Decimal
    positions_value: Decimal
    equity: Decimal
    pnl: Decimal
    realized_pnl: Decimal
    unrealized_pnl: Decimal
    total_fees: Decimal
    dividend_income: Decimal
    closed_trades: int
    winning_trades: int
    return_pct: Decimal
    max_drawdown_value: Decimal
    max_drawdown_pct: Decimal
    peak_equity: Decimal
    cost_basis: dict[str, Decimal]
    average_cost: dict[str, Decimal]

    def as_dict(self) -> dict[str, object]:
        """Representación JSON-compatible, conservando precisión útil para UI/tests."""

        return {
            "initial_cash": _api_number(self.initial_cash),
            "cash": _api_number(self.cash),
            "available_cash": _api_number(self.cash),
            "positions_value": _api_number(self.positions_value),
            "equity": _api_number(self.equity),
            "pnl": _api_number(self.pnl),
            "realized_pnl": _api_number(self.realized_pnl),
            "unrealized_pnl": _api_number(self.unrealized_pnl),
            "total_fees": _api_number(self.total_fees),
            "dividend_income": _api_number(self.dividend_income),
            "closed_trades": self.closed_trades,
            "winning_trades": self.winning_trades,
            "win_rate_pct": _api_number(
                Decimal(self.winning_trades) / Decimal(self.closed_trades) * Decimal("100")
                if self.closed_trades else ZERO
            ),
            "return_pct": _api_number(self.return_pct),
            "max_drawdown_value": _api_number(self.max_drawdown_value),
            "max_drawdown_pct": _api_number(self.max_drawdown_pct),
            "peak_equity": _api_number(self.peak_equity),
            "cost_basis": {symbol: _api_number(value) for symbol, value in self.cost_basis.items()},
            "average_cost": {symbol: _api_number(value) for symbol, value in self.average_cost.items()},
        }


def replay_trades(trades: Sequence[Mapping[str, object]]) -> ReplayState:
    """Reconstruye posiciones, coste medio móvil, PnL realizado y comisiones.

    El precio guardado en el ledger ya incluye el deslizamiento aplicado en la
    ejecución. Por ello el coste de compra suma su comisión y el ingreso de una
    venta resta su comisión: el deslizamiento y las comisiones se contabilizan
    una sola vez.
    """

    quantities: dict[str, Decimal] = {}
    cost_basis: dict[str, Decimal] = {}
    realized_pnl = ZERO
    total_fees = ZERO
    closed_trades = 0
    winning_trades = 0

    for trade in trades:
        symbol = str(trade["symbol"])
        side = str(trade["side"]).upper()
        quantity = as_decimal(trade["quantity"])
        price = as_decimal(trade["price"])
        fee = as_decimal(trade["fee"])
        if quantity <= ZERO:
            raise AccountingIntegrityError(f"Cantidad no positiva en {symbol}.")
        if price <= ZERO:
            raise AccountingIntegrityError(f"Precio no positivo en {symbol}.")
        if fee < ZERO:
            raise AccountingIntegrityError(f"Comisión negativa en {symbol}.")

        total_fees += fee
        if side == "BUY":
            quantities[symbol] = quantities.get(symbol, ZERO) + quantity
            cost_basis[symbol] = cost_basis.get(symbol, ZERO) + quantity * price + fee
            continue

        if side != "SELL":
            raise AccountingIntegrityError(f"Lado de operación inválido: {side}.")

        held_quantity = quantities.get(symbol, ZERO)
        if quantity > held_quantity + EPSILON:
            raise AccountingIntegrityError(f"Venta superior a la posición de {symbol}.")
        if held_quantity <= ZERO:
            raise AccountingIntegrityError(f"Venta sin posición de {symbol}.")

        held_basis = cost_basis[symbol]
        average_cost = held_basis / held_quantity
        sold_basis = average_cost * quantity
        trade_pnl = quantity * price - fee - sold_basis
        realized_pnl += trade_pnl
        closed_trades += 1
        if trade_pnl > ZERO:
            winning_trades += 1
        remaining_quantity = held_quantity - quantity
        remaining_basis = held_basis - sold_basis

        if remaining_quantity <= EPSILON:
            quantities.pop(symbol, None)
            cost_basis.pop(symbol, None)
        else:
            quantities[symbol] = remaining_quantity
            cost_basis[symbol] = max(ZERO, remaining_basis)

    return ReplayState(quantities, cost_basis, realized_pnl, total_fees, closed_trades, winning_trades, ZERO)


def replay_trades_with_actions(
    trades: Sequence[Mapping[str, object]],
    corporate_actions: Sequence[Mapping[str, object]],
) -> ReplayState:
    """Reproduce trades while applying splits and cash dividends chronologically.

    Splits change units but not total cost basis. A dividend entitlement is
    captured on ``ex_date`` and paid on ``pay_date``. This keeps the event ledger
    separate from orders and prevents applying a dividend twice.
    """

    quantities: dict[str, Decimal] = {}
    cost_basis: dict[str, Decimal] = {}
    realized_pnl = ZERO
    total_fees = ZERO
    dividend_income = ZERO
    closed_trades = 0
    winning_trades = 0
    events: list[tuple[str, int, str, Mapping[str, object]]] = []

    for trade in trades:
        raw_date = trade.get("date")
        if not isinstance(raw_date, str):
            raise AccountingIntegrityError("Las operaciones temporales requieren fecha.")
        events.append((raw_date, 2, "trade", trade))
    for action in corporate_actions:
        action_type = str(action.get("action_type"))
        ex_date = action.get("ex_date")
        if not isinstance(ex_date, str):
            raise AccountingIntegrityError("El evento corporativo requiere ex_date.")
        if action_type == "split":
            events.append((ex_date, 0, "split", action))
            continue
        if action_type == "cash_dividend":
            events.append((ex_date, 1, "dividend_ex", action))
            pay_date = action.get("pay_date")
            if not isinstance(pay_date, str):
                raise AccountingIntegrityError("El dividendo requiere pay_date para liquidar efectivo.")
            events.append((pay_date, 3, "dividend_pay", action))
            continue
        raise AccountingIntegrityError(f"Evento corporativo no soportado: {action_type}.")

    entitlements: dict[str, Decimal] = {}
    for event_date, _, event_type, payload in sorted(events, key=lambda item: (item[0], item[1], str(item[3].get("id", "")))):
        if event_type == "split":
            symbol = str(payload["symbol"])
            split_from = as_decimal(payload["split_from"])
            split_to = as_decimal(payload["split_to"])
            if split_from <= ZERO or split_to <= ZERO:
                raise AccountingIntegrityError(f"Ratio de split inválido para {symbol}.")
            if symbol in quantities:
                quantities[symbol] *= split_to / split_from
            continue

        if event_type == "dividend_ex":
            symbol = str(payload["symbol"])
            entitlements[str(payload["id"])] = quantities.get(symbol, ZERO)
            continue

        if event_type == "dividend_pay":
            amount = as_decimal(payload["cash_amount"])
            if amount < ZERO:
                raise AccountingIntegrityError("Dividendo negativo.")
            income = entitlements.get(str(payload["id"]), ZERO) * amount
            dividend_income += income
            realized_pnl += income
            continue

        trade = payload
        symbol = str(trade["symbol"])
        side = str(trade["side"]).upper()
        quantity = as_decimal(trade["quantity"])
        price = as_decimal(trade["price"])
        fee = as_decimal(trade["fee"])
        if quantity <= ZERO:
            raise AccountingIntegrityError(f"Cantidad no positiva en {symbol}.")
        if price <= ZERO:
            raise AccountingIntegrityError(f"Precio no positivo en {symbol}.")
        if fee < ZERO:
            raise AccountingIntegrityError(f"Comisión negativa en {symbol}.")
        total_fees += fee
        if side == "BUY":
            quantities[symbol] = quantities.get(symbol, ZERO) + quantity
            cost_basis[symbol] = cost_basis.get(symbol, ZERO) + quantity * price + fee
            continue
        if side != "SELL":
            raise AccountingIntegrityError(f"Lado de operación inválido: {side}.")
        held_quantity = quantities.get(symbol, ZERO)
        if quantity > held_quantity + API_QUANTUM:
            raise AccountingIntegrityError(f"Venta superior a la posición de {symbol}.")
        if held_quantity <= ZERO:
            raise AccountingIntegrityError(f"Venta sin posición de {symbol}.")
        held_basis = cost_basis[symbol]
        average_cost = held_basis / held_quantity
        sold_basis = average_cost * quantity
        trade_pnl = quantity * price - fee - sold_basis
        realized_pnl += trade_pnl
        closed_trades += 1
        if trade_pnl > ZERO:
            winning_trades += 1
        remaining_quantity = held_quantity - quantity
        remaining_basis = held_basis - sold_basis
        if remaining_quantity <= API_QUANTUM:
            quantities.pop(symbol, None)
            cost_basis.pop(symbol, None)
        else:
            quantities[symbol] = remaining_quantity
            cost_basis[symbol] = max(ZERO, remaining_basis)

    return ReplayState(quantities, cost_basis, realized_pnl, total_fees, closed_trades, winning_trades, dividend_income)


def _max_drawdown(equity_points: Sequence[Decimal]) -> tuple[Decimal, Decimal, Decimal]:
    peak = ZERO
    peak_at_max_drawdown = ZERO
    max_value = ZERO
    max_pct = ZERO
    for equity in equity_points:
        if equity > peak:
            peak = equity
        if peak <= ZERO:
            continue
        drawdown_value = peak - equity
        drawdown_pct = drawdown_value / peak * Decimal("100")
        if drawdown_value > max_value:
            max_value = drawdown_value
            max_pct = drawdown_pct
            peak_at_max_drawdown = peak
    return max_value, max_pct, peak_at_max_drawdown if max_value > ZERO else peak


def calculate_accounting(
    *,
    initial_cash: object,
    cash: object,
    positions: Mapping[str, object],
    prices: Mapping[str, object],
    trades: Sequence[Mapping[str, object]],
    snapshots: Sequence[Mapping[str, object]],
    corporate_actions: Sequence[Mapping[str, object]] = (),
) -> AccountingMetrics:
    """Calcula el estado completo de una cartera a partir del ledger existente."""

    initial = as_decimal(initial_cash)
    available_cash = as_decimal(cash)
    if initial <= ZERO:
        raise AccountingIntegrityError("El capital inicial debe ser positivo.")
    if available_cash < -EPSILON:
        raise AccountingIntegrityError("El efectivo no puede ser negativo.")

    replay = replay_trades_with_actions(trades, corporate_actions) if corporate_actions else replay_trades(trades)
    current_positions: dict[str, Decimal] = {}
    for symbol, raw_quantity in positions.items():
        quantity = as_decimal(raw_quantity)
        if quantity < -EPSILON:
            raise AccountingIntegrityError(f"Posición negativa de {symbol}.")
        if quantity > EPSILON:
            current_positions[symbol] = quantity

    position_tolerance = API_QUANTUM if corporate_actions else EPSILON
    for symbol, replayed_quantity in replay.quantities.items():
        current_quantity = current_positions.get(symbol, ZERO)
        if abs(replayed_quantity - current_quantity) > position_tolerance:
            raise AccountingIntegrityError(f"Ledger y posición no coinciden para {symbol}.")
    for symbol in current_positions:
        if symbol not in replay.quantities:
            raise AccountingIntegrityError(f"Posición sin operaciones para {symbol}.")

    positions_value = ZERO
    for symbol, quantity in current_positions.items():
        if symbol not in prices:
            raise AccountingIntegrityError(f"Falta precio para {symbol}.")
        positions_value += quantity * as_decimal(prices[symbol])

    equity = available_cash + positions_value
    open_cost_basis = {
        symbol: replay.cost_basis.get(symbol, ZERO) for symbol in current_positions
    }
    unrealized_pnl = positions_value - sum(open_cost_basis.values(), ZERO)
    pnl = equity - initial
    return_pct = pnl / initial * Decimal("100")

    equity_points = [as_decimal(snapshot["equity"]) for snapshot in snapshots]
    if not equity_points or abs(equity_points[-1] - equity) > EPSILON:
        equity_points.append(equity)
    max_drawdown_value, max_drawdown_pct, peak_equity = _max_drawdown(equity_points)
    average_cost = {
        symbol: basis / current_positions[symbol]
        for symbol, basis in open_cost_basis.items()
        if current_positions[symbol] > ZERO
    }

    return AccountingMetrics(
        initial_cash=initial,
        cash=available_cash,
        positions_value=positions_value,
        equity=equity,
        pnl=pnl,
        realized_pnl=replay.realized_pnl,
        unrealized_pnl=unrealized_pnl,
        total_fees=replay.total_fees,
        dividend_income=replay.dividend_income,
        closed_trades=replay.closed_trades,
        winning_trades=replay.winning_trades,
        return_pct=return_pct,
        max_drawdown_value=max_drawdown_value,
        max_drawdown_pct=max_drawdown_pct,
        peak_equity=peak_equity,
        cost_basis=open_cost_basis,
        average_cost=average_cost,
    )
