"""Características y etiquetas temporales para el agente experimental.

Este módulo no entrena modelos ni ejecuta órdenes. Construye únicamente
variables que estaban disponibles al cierre de la fecha de observación.
Los precios RAW se normalizan internamente para que splits y dividendos no
creen saltos artificiales en las etiquetas, sin modificar el dataset original.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from statistics import mean, pstdev
from typing import Mapping, Sequence

from temporal_data import TemporalDataset, event_available_on


FEATURE_NAMES = (
    "return_1d",
    "return_5d",
    "return_20d",
    "volatility_10d",
    "sma_gap_5_20",
    "momentum_10d",
    "volume_change_5d",
    "dividend_yield_20d",
)
FEATURE_WARMUP = 20
DEFAULT_BUY_THRESHOLD = 0.002
DEFAULT_SELL_THRESHOLD = -0.002


@dataclass(frozen=True)
class FeatureSample:
    date: str
    target_date: str
    features: dict[str, float]
    target_return: float
    target_label: str


def _decimal(value: object) -> Decimal:
    return value if isinstance(value, Decimal) else Decimal(str(value))


def _label_for_return(value: float, buy_threshold: float, sell_threshold: float) -> str:
    if value >= buy_threshold:
        return "BUY"
    if value <= sell_threshold:
        return "SELL"
    return "HOLD"


def _economic_series(
    dataset: TemporalDataset,
    symbol: str,
) -> tuple[list[str], list[Decimal], list[Decimal], list[Decimal]]:
    if symbol not in dataset.symbols:
        raise ValueError(f"Símbolo no disponible para el dataset RAW: {symbol}.")

    events_by_date: dict[str, list[Mapping[str, object]]] = {}
    for event in dataset.events:
        if event.get("symbol") == symbol:
            events_by_date.setdefault(str(event["ex_date"]), []).append(event)

    dates: list[str] = []
    adjusted_prices: list[Decimal] = []
    normalized_volumes: list[Decimal] = []
    dividends: list[Decimal] = []
    split_factor = Decimal("1")

    for row in dataset.rows:
        current_date = str(row["date"])
        for event in events_by_date.get(current_date, []):
            if not event_available_on(dict(event), current_date):
                continue
            if event.get("action_type") == "split":
                split_factor *= _decimal(event["split_to"]) / _decimal(event["split_from"])

        prices = row.get("prices")
        volumes = row.get("volumes")
        if not isinstance(prices, Mapping) or not isinstance(volumes, Mapping) or symbol not in prices or symbol not in volumes:
            raise ValueError(f"Faltan precio o volumen RAW para {symbol} en {current_date}.")
        close = _decimal(prices[symbol])
        volume = _decimal(volumes[symbol])
        adjusted_prices.append(close * split_factor)
        normalized_volumes.append(volume / split_factor if split_factor else volume)
        cash_dividend = sum(
            (
                _decimal(event["cash_amount"]) * split_factor
                for event in events_by_date.get(current_date, [])
                if event.get("action_type") == "cash_dividend"
                and event_available_on(dict(event), current_date)
            ),
            Decimal("0"),
        )
        dividends.append(cash_dividend)
        dates.append(current_date)

    return dates, adjusted_prices, normalized_volumes, dividends


def _features_at(
    dates: Sequence[str],
    prices: Sequence[Decimal],
    volumes: Sequence[Decimal],
    dividends: Sequence[Decimal],
    observation_index: int,
) -> dict[str, float]:
    if observation_index < FEATURE_WARMUP or observation_index >= len(prices):
        raise ValueError(f"Se requieren al menos {FEATURE_WARMUP} observaciones previas.")

    daily_returns = [
        float(prices[index] / prices[index - 1] - Decimal("1"))
        for index in range(1, observation_index + 1)
    ]
    short_average = mean(float(value) for value in prices[observation_index - 4 : observation_index + 1])
    long_average = mean(float(value) for value in prices[observation_index - 19 : observation_index + 1])
    volume_window = [float(value) for value in volumes[observation_index - 4 : observation_index]]
    volume_base = mean(volume_window) if volume_window else 0.0
    dividend_window = sum(dividends[observation_index - 19 : observation_index + 1], Decimal("0"))
    current_price = prices[observation_index]

    values = {
        "return_1d": daily_returns[-1],
        "return_5d": float(prices[observation_index] / prices[observation_index - 5] - Decimal("1")),
        "return_20d": float(prices[observation_index] / prices[observation_index - 20] - Decimal("1")),
        "volatility_10d": pstdev(daily_returns[-10:]) if len(daily_returns[-10:]) > 1 else 0.0,
        "sma_gap_5_20": short_average / long_average - 1.0 if long_average else 0.0,
        "momentum_10d": float(prices[observation_index] / prices[observation_index - 10] - Decimal("1")),
        "volume_change_5d": float(volumes[observation_index] / Decimal(str(volume_base)) - Decimal("1")) if volume_base else 0.0,
        "dividend_yield_20d": float(dividend_window / current_price) if current_price else 0.0,
    }
    if set(values) != set(FEATURE_NAMES):
        raise RuntimeError("El esquema de características no coincide con FEATURE_NAMES.")
    return {name: float(values[name]) for name in FEATURE_NAMES}


def feature_vector_for_observation(dataset: TemporalDataset, symbol: str, observation_index: int) -> dict[str, float]:
    """Construye una fila de inferencia usando datos hasta ``observation_index``."""

    dates, prices, volumes, dividends = _economic_series(dataset, symbol)
    if observation_index >= len(dates):
        raise ValueError("La observación está fuera del dataset.")
    return _features_at(dates, prices, volumes, dividends, observation_index)


def build_feature_samples(
    dataset: TemporalDataset,
    symbol: str,
    *,
    buy_threshold: float = DEFAULT_BUY_THRESHOLD,
    sell_threshold: float = DEFAULT_SELL_THRESHOLD,
) -> list[FeatureSample]:
    """Devuelve muestras con etiqueta futura, separada de sus características."""

    if buy_threshold <= 0 or sell_threshold >= 0 or sell_threshold >= buy_threshold:
        raise ValueError("Los umbrales BUY/SELL deben estar separados alrededor de cero.")
    dates, prices, volumes, dividends = _economic_series(dataset, symbol)
    samples: list[FeatureSample] = []
    for observation_index in range(FEATURE_WARMUP, len(dates) - 1):
        target_return = float(prices[observation_index + 1] / prices[observation_index] - Decimal("1"))
        samples.append(
            FeatureSample(
                date=dates[observation_index],
                target_date=dates[observation_index + 1],
                features=_features_at(dates, prices, volumes, dividends, observation_index),
                target_return=target_return,
                target_label=_label_for_return(target_return, buy_threshold, sell_threshold),
            )
        )
    return samples


def feature_schema() -> dict[str, object]:
    return {
        "names": list(FEATURE_NAMES),
        "warmup_sessions": FEATURE_WARMUP,
        "price_basis": "RAW close normalized only for split continuity; dividends represented separately",
        "uses_future_features": False,
    }
