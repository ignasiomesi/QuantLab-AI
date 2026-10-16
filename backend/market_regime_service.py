"""Servicio de aplicación del agente de condiciones del mercado."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from market_regime import analyze_market_regime, train_market_regime
from market_regime_store import save_analysis


def run_market_regime(
    *,
    symbol: str | None = None,
    decision_date: str | date | None = None,
    model_id: str | None = None,
    model_dir: Path | str | None = None,
) -> dict[str, Any]:
    symbols = [symbol.upper()] if symbol else ["AAPL", "MSFT", "NVDA"]
    analyses: list[dict[str, Any]] = []
    for item in symbols:
        result = analyze_market_regime(
            symbol=item,
            decision_date=decision_date,
            model_id=model_id,
            model_dir=model_dir,
        )
        persisted, _ = save_analysis(result)
        analyses.append(persisted)
    return {
        "mode": "PAPER_ONLY",
        "agent_id": "market-regime",
        "contract_version": "multiagent-contract-v1",
        "analyses": analyses,
        "abstained": all(item["abstained"] for item in analyses),
        "predictive": False,
        "trading_recommendation": None,
    }


def train_market_regime_explicitly(**kwargs: Any) -> dict[str, Any]:
    """Punto explícito de entrenamiento; nunca se llama durante inferencia."""

    return train_market_regime(**kwargs)
