"""Application service for source ingestion; intentionally isolated from ML."""
from __future__ import annotations

import os
import re
from datetime import datetime
from typing import Any, Iterable

from news_analysis import analyze_text
from news_normalizer import NewsNormalizationError, normalize_item
from news_sources import fetch_source, get_source, source_catalog
from news_store import list_news, news_stats, save_news
from news_temporal import now_utc, iso_utc


def _safe_error(exc: BaseException) -> str:
    message = str(exc) or type(exc).__name__
    for name, value in os.environ.items():
        if value and any(token in name.upper() for token in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            message = message.replace(value, "[REDACTED]")
    return re.sub(r"(?i)(api[_-]?key|token|secret|password)=([^\s&;]+)", r"\1=[REDACTED]", message)


def _source_keys(source_keys: Iterable[str] | None) -> list[str]:
    keys = list(source_keys) if source_keys is not None else [item["key"] for item in source_catalog()]
    for key in keys:
        get_source(key)
    return keys


def ingest_news(
    source_keys: Iterable[str] | None = None,
    *,
    limit_per_source: int = 20,
    observed_at: datetime | str | None = None,
) -> dict[str, Any]:
    if not 1 <= int(limit_per_source) <= 100:
        raise ValueError("limit_per_source debe estar entre 1 y 100.")
    observed = iso_utc(observed_at) if observed_at is not None else now_utc()
    if not observed:
        raise ValueError("observed_at no es una fecha UTC válida.")
    inserted = duplicates = skipped = 0
    items: list[dict[str, Any]] = []
    results: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for key in _source_keys(source_keys):
        source = get_source(key)
        result = {"source_key": key, "source_name": source.name, "fetched": 0, "inserted": 0, "duplicates": 0, "skipped": 0}
        try:
            raw_items = fetch_source(key)
            result["fetched"] = min(len(raw_items), int(limit_per_source))
            for raw in raw_items[: int(limit_per_source)]:
                try:
                    record = normalize_item(source, raw, observed)
                    analysis = analyze_text(record["title"], record["summary"], source.default_symbol)
                    record["analysis"] = analysis
                    record["related_symbols"] = analysis["symbols"] or record["related_symbols"]
                    if record["category"] == "unclassified" and analysis["topics"]:
                        record["category"] = analysis["topics"][0]
                    stored, was_inserted = save_news(record)
                except NewsNormalizationError:
                    skipped += 1
                    result["skipped"] += 1
                    continue
                if was_inserted:
                    inserted += 1
                    result["inserted"] += 1
                else:
                    duplicates += 1
                    result["duplicates"] += 1
                items.append(stored)
        except (OSError, RuntimeError, ValueError) as exc:
            safe = _safe_error(exc)
            errors.append({"source_key": key, "error": safe})
            result["error"] = safe
        results.append(result)
    return {
        "mode": "RESEARCH_ONLY",
        "observed_at_utc": observed,
        "source_results": results,
        "inserted": inserted,
        "duplicates": duplicates,
        "skipped": skipped,
        "errors": errors,
        "items": items[-200:],
        "stats": news_stats(),
        "limitations": [
            "La fecha de publicación se conserva separada de la primera observación local.",
            "Los registros no se consideran point-in-time seguros: no se demuestra disponibilidad histórica ni ausencia de revisiones.",
            "Solo se almacena metadata y un resumen breve; no se descargan artículos completos.",
        ],
    }
