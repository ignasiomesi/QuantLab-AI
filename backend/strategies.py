"""Estrategias deterministas y auditables para el laboratorio de backtesting.

Las estrategias solo reciben precios hasta ``signal_index``. El motor ejecuta
la señal en el día siguiente, por lo que ninguna implementación puede leer el
precio de ejecución antes de decidir.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True)
class StrategySignal:
    action: str
    reason: str
    indicators: dict[str, float]


@dataclass(frozen=True)
class StrategyDefinition:
    key: str
    name: str
    version: str
    description: str
    defaults: dict[str, float | int]


class Strategy:
    definition: StrategyDefinition

    def signal(
        self,
        prices: Sequence[float],
        signal_index: int,
        execution_index: int,
        held_quantity: float,
        start_index: int,
    ) -> StrategySignal:
        raise NotImplementedError


class BuyAndHoldStrategy(Strategy):
    definition = StrategyDefinition(
        key="buy_hold",
        name="Buy & Hold",
        version="1.0",
        description="Compra al inicio del periodo y mantiene la posición hasta el cierre.",
        defaults={},
    )

    def signal(self, prices, signal_index, execution_index, held_quantity, start_index):
        if execution_index == start_index + 1 and held_quantity <= 0:
            return StrategySignal("BUY", "Entrada inicial de Buy & Hold.", {})
        return StrategySignal("HOLD", "Mantener la posición durante el periodo.", {})


def _validated_window(params: Mapping[str, object], key: str, default: int, minimum: int = 2) -> int:
    value = int(params.get(key, default))
    if value < minimum or value > 500:
        raise ValueError(f"{key} debe estar entre {minimum} y 500.")
    return value


def _validated_float(params: Mapping[str, object], key: str, default: float, low: float, high: float) -> float:
    value = float(params.get(key, default))
    if not low <= value <= high:
        raise ValueError(f"{key} debe estar entre {low} y {high}.")
    return value


class MovingAverageStrategy(Strategy):
    definition = StrategyDefinition(
        key="moving_average",
        name="Cruce de medias",
        version="1.0",
        description="Compra y vende con umbrales configurables entre medias móviles.",
        defaults={"short_window": 5, "long_window": 18, "buy_threshold_pct": 1.4, "sell_threshold_pct": -1.2},
    )

    def __init__(self, params: Mapping[str, object] | None = None):
        values = params or {}
        self.short_window = _validated_window(values, "short_window", 5)
        self.long_window = _validated_window(values, "long_window", 18)
        if self.short_window >= self.long_window:
            raise ValueError("short_window debe ser menor que long_window.")
        self.buy_threshold_pct = _validated_float(values, "buy_threshold_pct", 1.4, 0, 100)
        self.sell_threshold_pct = _validated_float(values, "sell_threshold_pct", -1.2, -100, 0)

    def signal(self, prices, signal_index, execution_index, held_quantity, start_index):
        observed = list(prices[: signal_index + 1])
        if len(observed) < self.long_window:
            return StrategySignal("HOLD", "Aún no hay suficientes cierres observados para las medias.", {})
        short = sum(observed[-self.short_window :]) / self.short_window
        long = sum(observed[-self.long_window :]) / self.long_window
        gap = (short / long - 1) * 100
        indicators = {"short_ma": round(short, 8), "long_ma": round(long, 8), "gap_pct": round(gap, 8)}
        if held_quantity > 0 and gap < self.sell_threshold_pct:
            return StrategySignal("SELL", f"La media corta cae por debajo del umbral de venta ({self.sell_threshold_pct:.2f} %).", indicators)
        if held_quantity <= 0 and gap > self.buy_threshold_pct:
            return StrategySignal("BUY", f"La media corta supera el umbral de compra ({self.buy_threshold_pct:.2f} %).", indicators)
        return StrategySignal("HOLD", "No se activa ningún umbral de cruce de medias.", indicators)


class MomentumStrategy(Strategy):
    definition = StrategyDefinition(
        key="momentum",
        name="Momentum",
        version="1.0",
        description="Usa únicamente el retorno observado de una ventana anterior, sin mirar el futuro.",
        defaults={"window": 10, "buy_threshold_pct": 1.0, "sell_threshold_pct": -1.0},
    )

    def __init__(self, params: Mapping[str, object] | None = None):
        values = params or {}
        self.window = _validated_window(values, "window", 10)
        self.buy_threshold_pct = _validated_float(values, "buy_threshold_pct", 1.0, 0, 100)
        self.sell_threshold_pct = _validated_float(values, "sell_threshold_pct", -1.0, -100, 0)

    def signal(self, prices, signal_index, execution_index, held_quantity, start_index):
        observed = list(prices[: signal_index + 1])
        if len(observed) <= self.window:
            return StrategySignal("HOLD", "Aún no hay suficientes cierres observados para momentum.", {})
        base = observed[-self.window - 1]
        latest = observed[-1]
        momentum = (latest / base - 1) * 100
        indicators = {"window": float(self.window), "momentum_pct": round(momentum, 8)}
        if held_quantity > 0 and momentum < self.sell_threshold_pct:
            return StrategySignal("SELL", f"El momentum cae por debajo del umbral de venta ({self.sell_threshold_pct:.2f} %).", indicators)
        if held_quantity <= 0 and momentum > self.buy_threshold_pct:
            return StrategySignal("BUY", f"El momentum supera el umbral de compra ({self.buy_threshold_pct:.2f} %).", indicators)
        return StrategySignal("HOLD", "No se activa ningún umbral de momentum.", indicators)


STRATEGY_TYPES = {
    "buy_hold": BuyAndHoldStrategy,
    "moving_average": MovingAverageStrategy,
    "momentum": MomentumStrategy,
}


def make_strategy(key: str, params: Mapping[str, object] | None = None) -> Strategy:
    try:
        strategy_type = STRATEGY_TYPES[key]
    except KeyError as exc:
        raise ValueError(f"Estrategia desconocida: {key}.") from exc
    return strategy_type(params) if key != "buy_hold" else strategy_type()


def strategy_catalog() -> list[dict[str, object]]:
    return [
        {
            "key": definition.key,
            "name": definition.name,
            "version": definition.version,
            "description": definition.description,
            "defaults": definition.defaults,
        }
        for definition in (strategy_type.definition for strategy_type in STRATEGY_TYPES.values())
    ]
