"""Proveedor de precios sintéticos o CSV histórico para simulación exclusivamente virtual."""
from __future__ import annotations

from datetime import date, timedelta
import os
from pathlib import Path
from historical import load_prices
from functools import lru_cache
from math import sin, cos
from random import Random

from config import load_backend_env

load_backend_env()

SYNTHETIC_SYMBOLS = {
    "NUBE": {"name": "Nube Tech", "sector": "Tecnología", "color": "#8b9cf8"},
    "SOL": {"name": "Solaris Energy", "sector": "Energía", "color": "#f5b66d"},
    "RIO": {"name": "Río Retail", "sector": "Consumo", "color": "#66d4bb"},
}

HISTORICAL_SYMBOLS = {
    "AAPL": {"name": "Apple", "sector": "Tecnología", "color": "#8b9cf8"},
    "MSFT": {"name": "Microsoft", "sector": "Tecnología", "color": "#66d4bb"},
    "NVDA": {"name": "NVIDIA", "sector": "Tecnología", "color": "#f5b66d"},
}
MODE = os.environ.get("AI_INVEST_MARKET_MODE", "SYNTHETIC").strip().upper()
if MODE not in {"SYNTHETIC", "HISTORICAL_CSV"}:
    raise ValueError("AI_INVEST_MARKET_MODE debe ser SYNTHETIC o HISTORICAL_CSV")
SYMBOLS = HISTORICAL_SYMBOLS if MODE == "HISTORICAL_CSV" else SYNTHETIC_SYMBOLS
SOURCE = MODE


@lru_cache(maxsize=1)
def synthetic_market_data() -> list[dict]:
    rng = Random(42)
    days: list[dict] = []
    current = date(2025, 1, 1)
    i = 0
    last = {"NUBE": 21.0, "SOL": 17.5, "RIO": 13.0}
    while len(days) < 130:
        if current.weekday() < 5:
            prices = {}
            for symbol in SYNTHETIC_SYMBOLS:
                drift = {"NUBE": 0.0012, "SOL": 0.0001, "RIO": -0.0002}[symbol]
                wave = {
                    "NUBE": 0.017 * sin(i / 5),
                    "SOL": 0.021 * sin(i / 8 + 0.9),
                    "RIO": 0.016 * cos(i / 6 - 1.2),
                }[symbol]
                variation = drift + wave + rng.uniform(-0.014, 0.014)
                last[symbol] = max(1.0, round(last[symbol] * (1 + variation), 4))
                prices[symbol] = last[symbol]
            days.append({"date": current.isoformat(), "prices": prices})
            i += 1
        current += timedelta(days=1)
    return days


@lru_cache(maxsize=1)
def market_data() -> list[dict]:
    if MODE == "HISTORICAL_CSV":
        path = Path(os.environ.get("AI_INVEST_PRICE_CSV", Path(__file__).parent / "data" / "prices.csv"))
        return load_prices(path)
    return synthetic_market_data()


def moving_average(values: list[float], window: int) -> float:
    return sum(values[-window:]) / window


def decision_for_symbol(symbol: str, day_index: int, held: float) -> dict:
    """Regla transparente sin datos futuros: medias de 5 y 18 días.

    Una demostración matemática, NO un modelo entrenado ni asesoría financiera.
    """
    prices = [day["prices"][symbol] for day in market_data()[: day_index + 1]]
    ma5, ma18 = moving_average(prices, 5), moving_average(prices, 18)
    gap = (ma5 / ma18 - 1) * 100
    if held > 1e-8 and gap < -1.2:
        action, explanation = "SELL", "La media de 5 días está más de 1,2 % debajo de la de 18 días."
    elif held < 1e-8 and gap > 1.4:
        action, explanation = "BUY", "La media de 5 días supera la de 18 días por más de 1,4 %."
    else:
        action, explanation = "HOLD", "No se activa ninguna señal según las medias de 5 y 18 días."
    return {
        "symbol": symbol,
        "action": action,
        "reason": explanation,
        "ma5": round(ma5, 4),
        "ma18": round(ma18, 4),
        "gap_pct": round(gap, 2),
    }
