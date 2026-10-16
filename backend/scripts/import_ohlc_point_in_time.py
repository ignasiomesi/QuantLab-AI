"""Prepara un paquete local raw + eventos corporativos de OHLC.io.

El adaptador no modifica ``backend/data/prices.csv`` ni ``source.json``. Cada
ejecución crea una carpeta versionada con barras raw, acciones separadas y un
manifiesto con hashes. Debido a las limitaciones documentadas de timestamps de
anuncio de OHLC.io, el manifiesto queda marcado como no demostrado point-in-time.
"""
from __future__ import annotations

import csv
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import get_config, require_config  # noqa: E402
from historical import TICKERS, sha256_file  # noqa: E402
from temporal_data import (  # noqa: E402
    parse_dividend_payload,
    parse_raw_eod_payload,
    parse_split_payload,
)

API_BASE = "https://api.ohlc.io"
EOD_ENDPOINT = f"{API_BASE}/v1/eod"
SPLITS_ENDPOINT = f"{API_BASE}/v1/splits"
ACTIONS_ENDPOINT = f"{API_BASE}/v1/corporate-actions"
SOURCE_SYMBOLS = {symbol: f"XNAS:{symbol}" for symbol in TICKERS}
MAX_PAGE_SIZE = 500
MAX_PAGES = 20
SNAPSHOT_SCHEMA_VERSION = "raw-actions-v2"


def _date_config() -> tuple[date, date, date]:
    start_raw = get_config("QUANTLAB_HISTORY_START", "2023-01-01")
    end_raw = get_config("QUANTLAB_HISTORY_END", date.today().isoformat())
    as_of_raw = get_config("QUANTLAB_HISTORY_AS_OF", end_raw)
    try:
        start = date.fromisoformat(start_raw)
        end = date.fromisoformat(end_raw)
        as_of = date.fromisoformat(as_of_raw)
    except ValueError as exc:
        raise RuntimeError("QUANTLAB_HISTORY_START/END/AS_OF debe usar YYYY-MM-DD.") from exc
    if start > end:
        raise RuntimeError("La fecha inicial no puede ser posterior a la fecha final.")
    if end > date.today() or as_of > date.today():
        raise RuntimeError("El rango y as_of no pueden estar en el futuro.")
    if as_of < end:
        raise RuntimeError("QUANTLAB_HISTORY_AS_OF debe cubrir todo el rango solicitado.")
    return start, end, as_of


def _chunks(start: date, end: date):
    current = start
    while current <= end:
        chunk_end = min(end, current + timedelta(days=364))
        yield current, chunk_end
        current = chunk_end + timedelta(days=1)


def _request_json(endpoint: str, key: str, params: dict[str, str], cursor: str | None = None) -> dict[str, object]:
    query = dict(params)
    if cursor:
        query["cursor"] = cursor
    request = urllib.request.Request(
        f"{endpoint}?{urllib.parse.urlencode(query)}",
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
            "User-Agent": "QuantLabAI-educational/0.3.3",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read(20_000_000).decode("utf-8-sig", errors="replace")
    except urllib.error.HTTPError as exc:
        messages = {
            401: "credencial ausente o inválida",
            403: "capacidad o historial no autorizado por la cuenta o el plan",
            429: "límite de solicitudes o créditos alcanzado",
        }
        raise RuntimeError(f"OHLC rechazó la consulta: {messages.get(exc.code, f'HTTP {exc.code}') }.") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"No fue posible consultar OHLC: {type(exc).__name__}.") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("OHLC no devolvió JSON válido.") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("OHLC devolvió una respuesta inesperada.")
    return payload


def _paged(endpoint: str, key: str, params: dict[str, str], parser):
    collected = []
    cursor: str | None = None
    for _ in range(MAX_PAGES):
        payload = _request_json(endpoint, key, params, cursor)
        collected.extend(parser(payload))
        meta = payload.get("meta")
        if not isinstance(meta, dict) or meta.get("next_cursor") is None:
            return collected
        next_cursor = meta.get("next_cursor")
        if not isinstance(next_cursor, str) or not next_cursor:
            raise RuntimeError("OHLC devolvió un cursor inválido.")
        cursor = next_cursor
    raise RuntimeError("OHLC superó el máximo de páginas permitido.")


def download_raw_bars(symbol: str, key: str, start: date, end: date, as_of: date) -> list[dict[str, object]]:
    params = {
        "symbols": SOURCE_SYMBOLS[symbol], "from": start.isoformat(), "to": end.isoformat(),
        "as_of": as_of.isoformat(), "adjustment": "raw", "order": "asc", "limit": str(MAX_PAGE_SIZE),
    }
    return _paged(EOD_ENDPOINT, key, params, lambda payload: parse_raw_eod_payload(payload, SOURCE_SYMBOLS[symbol], start, end))


def download_actions(symbol: str, key: str, start: date, end: date, as_of: date) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for chunk_start, chunk_end in _chunks(start, end):
        split_params = {
            "symbols": SOURCE_SYMBOLS[symbol], "from": chunk_start.isoformat(), "to": chunk_end.isoformat(),
            "as_of": as_of.isoformat(), "order": "asc", "limit": str(MAX_PAGE_SIZE),
        }
        events.extend(_paged(SPLITS_ENDPOINT, key, split_params, lambda payload: parse_split_payload(payload, SOURCE_SYMBOLS[symbol], chunk_start, chunk_end)))
        dividend_params = {
            "symbols": SOURCE_SYMBOLS[symbol], "from": chunk_start.isoformat(), "to": chunk_end.isoformat(),
            "as_of": as_of.isoformat(), "types": "cash_dividend", "order": "asc", "limit": str(MAX_PAGE_SIZE),
        }
        events.extend(_paged(ACTIONS_ENDPOINT, key, dividend_params, lambda payload: parse_dividend_payload(payload, SOURCE_SYMBOLS[symbol], chunk_start, chunk_end)))
    unique: dict[str, dict[str, object]] = {}
    for event in events:
        if str(event["id"]) in unique and unique[str(event["id"])] != event:
            raise RuntimeError(f"OHLC devolvió revisiones incompatibles para {event['id']}.")
        unique[str(event["id"])] = event
    return sorted(unique.values(), key=lambda event: (str(event["ex_date"]), str(event["id"])))


def _content_sha256(raw_bars_sha256: str, corporate_actions_sha256: str) -> str:
    """Hash the validated snapshot contents and its serialization schema."""

    value = f"{SNAPSHOT_SCHEMA_VERSION}:{raw_bars_sha256}:{corporate_actions_sha256}"
    return hashlib.sha256(value.encode("ascii")).hexdigest()


def _existing_snapshot(
    destination_root: Path,
    *,
    content_sha256: str,
    raw_bars_sha256: str,
    corporate_actions_sha256: str,
) -> Path | None:
    """Find an already validated snapshot without relying on its folder name.

    The fallback for legacy manifests without a content hash uses both file hashes, so
    old immutable packages remain reusable and are never rewritten.
    """

    if not destination_root.is_dir():
        return None
    for candidate in destination_root.iterdir():
        manifest_path = candidate / "manifest.json"
        if candidate.name.startswith(".staging-") or not candidate.is_dir() or not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(manifest, dict):
            continue
        if manifest.get("content_sha256") == content_sha256:
            return candidate
        if (
            not manifest.get("content_sha256")
            and manifest.get("raw_bars_sha256") == raw_bars_sha256
            and manifest.get("corporate_actions_sha256") == corporate_actions_sha256
        ):
            return candidate
    return None


def _write_package(
    bars: list[dict[str, object]],
    events: list[dict[str, object]],
    start: date,
    end: date,
    as_of: date,
    destination_root: Path,
) -> Path:
    date_counts: dict[str, int] = {}
    for row in bars:
        date_counts[str(row["date"])] = date_counts.get(str(row["date"]), 0) + 1
    if len(date_counts) < 25 or any(count != len(TICKERS) for count in date_counts.values()):
        raise RuntimeError("OHLC no dejó al menos 25 sesiones comunes raw para los tres símbolos.")
    destination_root.mkdir(parents=True, exist_ok=True)
    captured_at = datetime.now(timezone.utc)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=str(destination_root)))
    raw_path = staging / "raw_bars.csv"
    events_path = staging / "corporate_actions.json"
    manifest_path = staging / "manifest.json"
    try:
        with raw_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["date", "symbol", "open", "high", "low", "close", "volume"])
            for row in sorted(bars, key=lambda item: (str(item["date"]), str(item["symbol"]))):
                writer.writerow([
                    row["date"], row["symbol"], row["open"], row["high"], row["low"], row["close"], row["volume"],
                ])
        events_path.write_text(json.dumps({"schema_version": "1", "events": events}, ensure_ascii=False, indent=2), encoding="utf-8")
        raw_bars_sha256 = sha256_file(raw_path)
        corporate_actions_sha256 = sha256_file(events_path)
        content_sha256 = _content_sha256(raw_bars_sha256, corporate_actions_sha256)
        existing = _existing_snapshot(
            destination_root,
            content_sha256=content_sha256,
            raw_bars_sha256=raw_bars_sha256,
            corporate_actions_sha256=corporate_actions_sha256,
        )
        if existing is not None:
            shutil.rmtree(staging, ignore_errors=True)
            return existing

        dataset_id = (
            f"ohlc-raw-actions-{start.isoformat()}-{end.isoformat()}"
            f"-asof-{as_of.isoformat()}-content-{content_sha256[:16]}"
        )
        destination = destination_root / dataset_id
        manifest = {
            "dataset_id": dataset_id,
            "dataset_version": SNAPSHOT_SCHEMA_VERSION,
            "schema_version": SNAPSHOT_SCHEMA_VERSION,
            "provider": "OHLC.io",
            "provider_id": "ohlc.io",
            "source": "https://api.ohlc.io/v1/eod + /v1/splits + /v1/corporate-actions",
            "documentation": "https://ohlc.io/docs/corporate-actions",
            "downloaded_at_utc": captured_at.isoformat(),
            "captured_at_utc": captured_at.isoformat(),
            "as_of": as_of.isoformat(),
            "as_of_method": "single_knowledge_cutoff",
            "history_start": start.isoformat(),
            "history_end": end.isoformat(),
            "raw_bars_file": raw_path.name,
            "corporate_actions_file": events_path.name,
            "raw_bars_sha256": raw_bars_sha256,
            "corporate_actions_sha256": corporate_actions_sha256,
            "content_sha256": content_sha256,
            "point_in_time_safe": False,
            "point_in_time_warning": (
                "El paquete limita las respuestas al as_of indicado, pero OHLC.io no garantiza "
                "timestamps completos de anuncio/efectividad para demostrar point-in-time por decisión."
            ),
            "notes": "Barras raw independientes; eventos corporativos separados; no conecta brokers.",
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        try:
            staging.rename(destination)
        except OSError:
            # A concurrent process won the same content race. Reuse it only
            # after checking the manifest; never replace that directory.
            existing = _existing_snapshot(
                destination_root,
                content_sha256=content_sha256,
                raw_bars_sha256=raw_bars_sha256,
                corporate_actions_sha256=corporate_actions_sha256,
            )
            if existing is None:
                raise RuntimeError("Colisión concurrente al crear el snapshot temporal.")
            shutil.rmtree(staging, ignore_errors=True)
            return existing
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def main() -> None:
    key = require_config("OHLC_API_KEY")
    start, end, as_of = _date_config()
    bars: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    for symbol in TICKERS:
        print(f"Consultando barras raw OHLC para {symbol}...")
        bars.extend(download_raw_bars(symbol, key, start, end, as_of))
        print(f"Consultando acciones corporativas OHLC para {symbol}...")
        events.extend(download_actions(symbol, key, start, end, as_of))
    destination_raw = Path(get_config("QUANTLAB_PIT_DATA_DIR", str(ROOT / "data" / "point_in_time")))
    destination_root = destination_raw if destination_raw.is_absolute() else ROOT / destination_raw
    destination = _write_package(bars, events, start, end, as_of, destination_root)
    print(f"Dataset temporal raw validado: {len(bars)} barras y {len(events)} eventos")
    print(f"Guardado o reutilizado en {destination}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as exc:
        print(f"No se importó el dataset temporal: {exc}", file=sys.stderr)
        sys.exit(1)
