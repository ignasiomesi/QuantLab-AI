"""Application service for the news agent; it consumes stored observatory data only."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from news_agent import build_news_analysis, get_text_model
from news_agent_store import save_analysis
from news_store import list_news
from news_temporal import parse_utc


def _decision_timestamp(value: str | datetime | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    if isinstance(value, datetime):
        parsed = value
    else:
        parsed = parse_utc(value)
    if parsed is None:
        raise ValueError("decision_timestamp_utc no es una fecha UTC válida.")
    return parsed.astimezone(timezone.utc)


def run_news_agent(
    *,
    symbol: str | None = None,
    decision_timestamp_utc: str | datetime | None = None,
    agent: str = "auto",
    mode: str = "prospective",
    min_recent: int = 1,
    max_age_hours: int = 24,
    limit: int = 100,
) -> dict[str, Any]:
    if symbol:
        symbol = symbol.upper()
    if min_recent < 1:
        raise ValueError("min_recent debe ser al menos 1.")
    decision_at = _decision_timestamp(decision_timestamp_utc)
    model = get_text_model(agent)
    # This is intentionally a read from the observatory; it never calls a
    # source and therefore cannot change the first agent's prospective cycle.
    stored_items = list_news(limit=max(1, min(int(limit), 100)), symbol=symbol)
    result = build_news_analysis(
        stored_items,
        symbol=symbol,
        decision_at=decision_at,
        model=model,
        mode=mode,
        max_age_hours=max_age_hours,
        min_recent=min_recent,
    )
    result["data_used"]["min_recent"] = min_recent
    if result["data_used"]["news_count"] < min_recent:
        existing_reason = result.get("abstention_reason")
        result["abstained"] = True
        result["abstention_reason"] = existing_reason or f"Solo hay {result['data_used']['news_count']} noticia(s) válida(s); se requieren al menos {min_recent}."
        result["sentiment"]["label"] = "ABSTAIN"
        result["relevance"] = "INSUFFICIENT_EVIDENCE"
        result["uncertainty"] = "HIGH"
        result["explanation"] = result["abstention_reason"]
    persisted, _ = save_analysis(result)
    return persisted
