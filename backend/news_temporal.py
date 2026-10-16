"""Temporal integrity checks for the experimental news observatory.

Publication time is not the same as the time at which QuantLab AI observed a
record.  This module deliberately remains conservative: an ordered timestamp
does not prove point-in-time availability, because the provider's publication
and revision history is not independently available to the lab.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_utc(value: Any) -> datetime | None:
    if value is None or not str(value).strip():
        return None
    raw = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def iso_utc(value: Any) -> str | None:
    parsed = parse_utc(value)
    return parsed.isoformat() if parsed else None


def assess_temporal_integrity(
    published_at: Any,
    first_observed_at: Any,
    *,
    published_precision: str = "unknown",
) -> dict[str, Any]:
    """Assess ordering without claiming historical availability.

    ``point_in_time_safe`` is always false here.  A future publication relative
    to observation is explicitly invalid; a correctly ordered provider
    timestamp is only marked as ordered, since the provider's historical
    availability and revisions are not proven by a feed response.
    """

    published = parse_utc(published_at)
    observed = parse_utc(first_observed_at)
    published_iso = published.isoformat() if published else None
    observed_iso = observed.isoformat() if observed else None

    if observed is None:
        return {
            "status": "missing_first_observed_timestamp",
            "point_in_time_safe": False,
            "publication_before_observation": None,
            "published_at_utc": published_iso,
            "first_observed_at_utc": observed_iso,
            "warning": "No se puede evaluar la integridad sin la primera observación.",
        }
    if published is None:
        return {
            "status": "missing_publication_timestamp",
            "point_in_time_safe": False,
            "publication_before_observation": None,
            "published_at_utc": None,
            "first_observed_at_utc": observed_iso,
            "warning": "La fuente no entregó fecha de publicación; no es apta para replay histórico.",
        }
    if published > observed:
        return {
            "status": "publication_after_observation_invalid",
            "point_in_time_safe": False,
            "publication_before_observation": False,
            "published_at_utc": published_iso,
            "first_observed_at_utc": observed_iso,
            "warning": "La fecha de publicación es posterior a la observación; el registro es temporalmente inconsistente.",
        }
    if published_precision != "timestamp":
        return {
            "status": "ordered_date_only_not_proven",
            "point_in_time_safe": False,
            "publication_before_observation": True,
            "published_at_utc": published_iso,
            "first_observed_at_utc": observed_iso,
            "warning": "La fecha está ordenada, pero su precisión no permite demostrar disponibilidad intradía.",
        }
    return {
        "status": "ordered_not_point_in_time_proven",
        "point_in_time_safe": False,
        "publication_before_observation": True,
        "published_at_utc": published_iso,
        "first_observed_at_utc": observed_iso,
        "warning": "El orden temporal es coherente, pero el proveedor no demuestra disponibilidad histórica ni ausencia de revisiones.",
    }
