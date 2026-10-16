"""Official, public news source adapters for the experimental news lab.

Only feed/API metadata and a short provider summary are retained.  The
adapters never download article bodies or require paid credentials.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

from config import get_config


@dataclass(frozen=True)
class NewsSource:
    key: str
    name: str
    url: str
    source_kind: str
    default_symbol: str | None
    description: str
    access_note: str


SOURCES: tuple[NewsSource, ...] = (
    NewsSource(
        "sec_aapl", "SEC EDGAR · Apple", "https://data.sec.gov/submissions/CIK0000320193.json",
        "official_api", "AAPL", "Presentaciones públicas de Apple en EDGAR.",
        "API pública sin key; requiere User-Agent identificable y respeto de límites.",
    ),
    NewsSource(
        "sec_msft", "SEC EDGAR · Microsoft", "https://data.sec.gov/submissions/CIK0000789019.json",
        "official_api", "MSFT", "Presentaciones públicas de Microsoft en EDGAR.",
        "API pública sin key; requiere User-Agent identificable y respeto de límites.",
    ),
    NewsSource(
        "sec_nvda", "SEC EDGAR · NVIDIA", "https://data.sec.gov/submissions/CIK0001045810.json",
        "official_api", "NVDA", "Presentaciones públicas de NVIDIA en EDGAR.",
        "API pública sin key; requiere User-Agent identificable y respeto de límites.",
    ),
    NewsSource(
        "apple_newsroom", "Apple Newsroom", "https://www.apple.com/newsroom/rss-feed.rss",
        "official_rss", "AAPL", "Feed de titulares del newsroom oficial de Apple.",
        "RSS oficial; no se almacena el artículo completo.",
    ),
    NewsSource(
        "microsoft_newsroom", "Microsoft News", "https://news.microsoft.com/feed/",
        "official_rss", "MSFT", "Feed del newsroom oficial de Microsoft.",
        "RSS oficial; disponibilidad sujeta a cambios del sitio.",
    ),
    NewsSource(
        "nvidia_press", "NVIDIA Newsroom", "https://nvidianews.nvidia.com/cats/press_release.xml",
        "official_rss", "NVDA", "Feed oficial de comunicados de NVIDIA.",
        "RSS oficial; no se almacena el artículo completo.",
    ),
    NewsSource(
        "federal_reserve_press", "Federal Reserve Board", "https://www.federalreserve.gov/feeds/press_all.xml",
        "official_rss", None, "Comunicados económicos y regulatorios de la Reserva Federal.",
        "RSS oficial; no es una fuente específica de una empresa.",
    ),
)

_BY_KEY = {source.key: source for source in SOURCES}
_SEC_FORMS = {"8-K", "8-K/A", "10-K", "10-K/A", "10-Q", "10-Q/A", "6-K", "6-K/A", "20-F", "20-F/A"}


def source_catalog() -> list[dict[str, Any]]:
    return [
        {
            "key": source.key,
            "name": source.name,
            "url": source.url,
            "source_kind": source.source_kind,
            "default_symbol": source.default_symbol,
            "description": source.description,
            "access_note": source.access_note,
        }
        for source in SOURCES
    ]


def get_source(key: str) -> NewsSource:
    try:
        return _BY_KEY[key]
    except KeyError as exc:
        raise ValueError(f"Fuente de noticias no permitida: {key}") from exc


def _user_agent() -> str:
    return get_config("QUANTLAB_NEWS_USER_AGENT", "QuantLabAI-educational/0.5.2") or "QuantLabAI-educational/0.5.2"


def _read_url(url: str, *, user_agent: str, timeout: float = 20.0) -> bytes:
    request = urllib.request.Request(
        url,
        headers={"Accept": "application/xml, application/json, text/xml, */*", "User-Agent": user_agent},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read(8_000_000)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Fuente de noticias rechazó la consulta: HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Fuente de noticias inaccesible: {type(exc).__name__}.") from exc


def _parse_datetime(value: Any) -> str | None:
    if not value:
        return None
    raw = str(value).strip()
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        try:
            from email.utils import parsedate_to_datetime
            parsed = parsedate_to_datetime(raw)
        except (TypeError, ValueError, OverflowError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).isoformat()


def parse_source_datetime(value: Any) -> str | None:
    """Public parser shared by normalizers and source adapters."""

    return _parse_datetime(value)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _child_text(element: ET.Element, names: set[str]) -> str | None:
    for child in list(element):
        if _local_name(child.tag) in names and child.text:
            return child.text.strip()
    return None


def _feed_items(payload: bytes) -> list[dict[str, Any]]:
    try:
        root = ET.fromstring(payload)
    except ET.ParseError as exc:
        raise RuntimeError("El feed de noticias no contiene XML válido.") from exc
    items: list[dict[str, Any]] = []
    for element in root.iter():
        if _local_name(element.tag) not in {"item", "entry"}:
            continue
        link = _child_text(element, {"link"})
        if not link:
            for child in list(element):
                if _local_name(child.tag) == "link" and child.attrib.get("href"):
                    link = child.attrib["href"]
                    break
        items.append(
            {
                "external_id": _child_text(element, {"guid", "id"}),
                "title": _child_text(element, {"title"}),
                "url": link,
                "summary": _child_text(element, {"description", "summary", "content", "encoded"}),
                "published_at": _child_text(element, {"pubdate", "published", "updated", "date"}),
                "category": _child_text(element, {"category", "section"}),
            }
        )
    return items


def _fetch_sec(source: NewsSource, *, timeout: float = 20.0) -> list[dict[str, Any]]:
    payload = json.loads(_read_url(source.url, user_agent=_user_agent(), timeout=timeout).decode("utf-8"))
    recent = payload.get("filings", {}).get("recent", {})
    rows: list[dict[str, Any]] = []
    fields = {name: recent.get(name, []) for name in ("form", "filingDate", "acceptanceDateTime", "accessionNumber", "primaryDocument")}
    for index, form in enumerate(fields["form"][:100]):
        if str(form) not in _SEC_FORMS:
            continue
        accession = str(fields["accessionNumber"][index])
        document = str(fields["primaryDocument"][index])
        cik = source.url.rsplit("CIK", 1)[-1].split(".", 1)[0].lstrip("0") or "0"
        archive_url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{document}"
        acceptance = fields["acceptanceDateTime"][index] if index < len(fields["acceptanceDateTime"]) else None
        filed = fields["filingDate"][index] if index < len(fields["filingDate"]) else None
        rows.append(
            {
                "external_id": f"{accession}:{document}",
                "title": f"SEC {form} · {source.default_symbol}",
                "url": archive_url,
                "summary": "Registro público EDGAR; no se descargó el documento completo.",
                "published_at": _parse_datetime(acceptance or filed),
                "published_precision": "timestamp" if acceptance else "date",
                "category": form,
            }
        )
    return rows


def fetch_source(source_key: str, *, timeout: float = 20.0) -> list[dict[str, Any]]:
    source = get_source(source_key)
    if source.source_kind == "official_api":
        return _fetch_sec(source, timeout=timeout)
    payload = _read_url(source.url, user_agent=_user_agent(), timeout=timeout)
    return _feed_items(payload)
