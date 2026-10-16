"""Normalization and provenance fields for source news metadata."""
from __future__ import annotations

from hashlib import sha256
from html import unescape
import re
from typing import Any, Mapping
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from news_sources import NewsSource, parse_source_datetime
from news_temporal import assess_temporal_integrity, iso_utc


class NewsNormalizationError(ValueError):
    pass


_TAG_RE = re.compile(r"<[^>]+>")
_TRACKING_PREFIXES = ("utm_",)
_TRACKING_KEYS = {"gclid", "fbclid", "mc_cid", "mc_eid"}


def clean_text(value: Any, *, max_chars: int = 500) -> str:
    text = unescape(str(value or ""))
    text = _TAG_RE.sub(" ", text)
    text = " ".join(text.split()).strip()
    if len(text) > max_chars:
        return text[: max_chars - 1].rstrip() + "…"
    return text


def canonicalize_url(value: Any) -> str:
    raw = str(value or "").strip()
    parts = urlsplit(raw)
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        raise NewsNormalizationError("url_invalid")
    host = parts.hostname.lower() if parts.hostname else ""
    if not host:
        raise NewsNormalizationError("url_invalid")
    netloc = host
    if parts.port:
        netloc = f"{host}:{parts.port}"
    query = [
        (key, val)
        for key, val in parse_qsl(parts.query, keep_blank_values=True)
        if key.lower() not in _TRACKING_KEYS and not key.lower().startswith(_TRACKING_PREFIXES)
    ]
    return urlunsplit((parts.scheme.lower(), netloc, parts.path or "/", urlencode(query), ""))


def _precision(raw: Any, parsed: str | None, explicit: Any) -> str:
    if explicit:
        return str(explicit)
    if not parsed:
        return "unknown"
    value = str(raw or "")
    return "timestamp" if ("T" in value or ":" in value or "+" in value or "GMT" in value.upper()) else "date"


def normalize_item(source: NewsSource, raw: Mapping[str, Any], first_observed_at: Any) -> dict[str, Any]:
    title = clean_text(raw.get("title"), max_chars=300)
    if not title:
        raise NewsNormalizationError("missing_title")
    url = canonicalize_url(raw.get("url"))
    observed = iso_utc(first_observed_at)
    if not observed:
        raise NewsNormalizationError("invalid_first_observed_timestamp")
    raw_published = raw.get("published_at")
    published = parse_source_datetime(raw_published)
    precision = _precision(raw_published, published, raw.get("published_precision"))
    external_id = clean_text(raw.get("external_id"), max_chars=220) or None
    summary = clean_text(raw.get("summary"), max_chars=500)
    category = clean_text(raw.get("category"), max_chars=120) or "unclassified"
    identity = "|".join((source.key, url, external_id or title))
    news_id = sha256(identity.encode("utf-8")).hexdigest()
    content_hash = sha256("|".join((title, summary, url)).encode("utf-8")).hexdigest()
    temporal = assess_temporal_integrity(published, observed, published_precision=precision)
    return {
        "news_id": news_id,
        "external_id": external_id,
        "source_key": source.key,
        "source_name": source.name,
        "source_kind": source.source_kind,
        "source_url": source.url,
        "title": title,
        "url": url,
        "default_symbol": source.default_symbol,
        "related_symbols": [source.default_symbol] if source.default_symbol else [],
        "published_at_utc": published,
        "published_precision": precision,
        "first_observed_at_utc": observed,
        "category": category,
        "summary": summary,
        "temporal_status": temporal["status"],
        "temporal_warning": temporal["warning"],
        "temporal": temporal,
        "analysis": None,
        "content_hash": content_hash,
        "mode": "RESEARCH_ONLY",
    }
