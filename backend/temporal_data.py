"""Dataset raw y eventos corporativos para backtesting temporal.

Este módulo no descarga datos ni conoce FastAPI. Valida un paquete local
versionado compuesto por barras raw, eventos corporativos y un manifiesto con
hashes. La procedencia se conserva sin afirmar que el proveedor permita una
reconstrucción point-in-time completa.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import os
from pathlib import Path
from typing import Any

TEMPORAL_DATASET_KEY = "HISTORICAL_RAW_PIT"
TEMPORAL_DATASET_NAME = "Histórico raw + eventos corporativos"
TEMPORAL_SYMBOLS = {"AAPL": "XNAS:AAPL", "MSFT": "XNAS:MSFT", "NVDA": "XNAS:NVDA"}
MIN_OBSERVATIONS = 25
DEFAULT_TEMPORAL_DIR = Path(__file__).resolve().parent / "data" / "point_in_time"
RAW_COLUMNS = {"date", "symbol", "open", "high", "low", "close", "volume"}


class TemporalDataIntegrityError(ValueError):
    """El paquete raw/eventos no puede utilizarse sin asumir datos."""


@dataclass(frozen=True)
class TemporalDataset:
    rows: list[dict[str, object]]
    events: list[dict[str, object]]
    metadata: dict[str, object]
    symbols: dict[str, str]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _decimal(value: object, field: str, *, positive: bool = True) -> Decimal:
    if not isinstance(value, str):
        raise TemporalDataIntegrityError(f"{field} debe conservarse como cadena decimal.")
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise TemporalDataIntegrityError(f"{field} no es un decimal válido.") from exc
    if not number.is_finite() or (positive and number <= 0) or (not positive and number < 0):
        raise TemporalDataIntegrityError(f"{field} está fuera de rango.")
    return number


def _iso_date(value: object, field: str, *, required: bool = True) -> str | None:
    if value is None and not required:
        return None
    if not isinstance(value, str):
        raise TemporalDataIntegrityError(f"{field} debe ser una fecha ISO.")
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise TemporalDataIntegrityError(f"{field} no es una fecha ISO válida.") from exc


def _iso_datetime_date(value: object, field: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TemporalDataIntegrityError(f"{field} debe ser una fecha-hora ISO.")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).date().isoformat()
    except ValueError as exc:
        raise TemporalDataIntegrityError(f"{field} no es una fecha-hora ISO válida.") from exc


def _symbol_to_ticker(value: object) -> str:
    if not isinstance(value, str):
        raise TemporalDataIntegrityError("El símbolo del dataset no es válido.")
    normalized = value.upper().split(":")[-1]
    if normalized not in TEMPORAL_SYMBOLS:
        raise TemporalDataIntegrityError(f"Símbolo no permitido en este laboratorio: {value}.")
    return normalized


def parse_raw_eod_payload(
    payload: object,
    expected_symbol: str,
    start: date,
    end: date,
) -> list[dict[str, object]]:
    """Valida una respuesta raw de ``/v1/eod`` sin aceptar ajustes."""

    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise TemporalDataIntegrityError("OHLC no devolvió una respuesta EOD raw válida.")
    expected = expected_symbol.upper()
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    for raw in payload["data"]:
        if not isinstance(raw, dict):
            raise TemporalDataIntegrityError("OHLC devolvió una fila raw inválida.")
        if _symbol_to_ticker(raw.get("symbol")) != _symbol_to_ticker(expected):
            raise TemporalDataIntegrityError("OHLC devolvió un símbolo distinto al solicitado.")
        day = _iso_date(raw.get("date"), "date")
        assert day is not None
        parsed_day = date.fromisoformat(day)
        if parsed_day < start or parsed_day > end:
            raise TemporalDataIntegrityError(f"OHLC devolvió una fila fuera del rango: {day}.")
        if parsed_day > date.today() or parsed_day.weekday() >= 5:
            raise TemporalDataIntegrityError(f"OHLC devolvió una fecha no operativa o futura: {day}.")
        if day in seen:
            raise TemporalDataIntegrityError(f"OHLC repitió la fecha {day}.")
        adjustment = raw.get("adjustment")
        if adjustment not in (None, "raw"):
            raise TemporalDataIntegrityError("El dataset raw no puede mezclar barras ajustadas.")
        values = {field: _decimal(raw.get(field), field) for field in ("open", "high", "low", "close")}
        if values["low"] > values["high"]:
            raise TemporalDataIntegrityError(f"OHLC tiene low > high en {day}.")
        if not values["low"] <= values["open"] <= values["high"]:
            raise TemporalDataIntegrityError(f"OHLC tiene open fuera del rango en {day}.")
        if not values["low"] <= values["close"] <= values["high"]:
            raise TemporalDataIntegrityError(f"OHLC tiene close fuera del rango en {day}.")
        volume = _decimal(raw.get("volume"), "volume", positive=False)
        if volume != volume.to_integral_value():
            raise TemporalDataIntegrityError(f"El volumen no es entero en {day}.")
        rows.append({"date": day, "symbol": _symbol_to_ticker(expected), **values, "volume": volume})
        seen.add(day)
    return rows


def _cash_amount(row: dict[str, Any]) -> tuple[Decimal, str | None]:
    legs = row.get("legs")
    if not isinstance(legs, list):
        raise TemporalDataIntegrityError("El dividendo no contiene legs.")
    cash_legs = [leg for leg in legs if isinstance(leg, dict) and leg.get("cash_amount") is not None]
    if len(cash_legs) != 1:
        raise TemporalDataIntegrityError("El dividendo no tiene exactamente un cash leg.")
    leg = cash_legs[0]
    return _decimal(leg.get("cash_amount"), "cash_amount", positive=False), leg.get("currency_code")


def parse_split_payload(payload: object, expected_symbol: str, start: date, end: date) -> list[dict[str, object]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise TemporalDataIntegrityError("OHLC no devolvió una respuesta de splits válida.")
    events: list[dict[str, object]] = []
    for raw in payload["data"]:
        if not isinstance(raw, dict):
            raise TemporalDataIntegrityError("OHLC devolvió un split inválido.")
        ticker = _symbol_to_ticker(raw.get("symbol"))
        if ticker != _symbol_to_ticker(expected_symbol):
            raise TemporalDataIntegrityError("OHLC devolvió un split de otro símbolo.")
        ex_date = _iso_date(raw.get("execution_date"), "execution_date")
        assert ex_date is not None
        if not start <= date.fromisoformat(ex_date) <= end:
            continue
        split_from = _decimal(raw.get("split_from"), "split_from")
        split_to = _decimal(raw.get("split_to"), "split_to")
        if raw.get("is_cancelled") is True or split_from <= 0 or split_to <= 0:
            continue
        announced_date = _iso_datetime_date(raw.get("announced_at"), "announced_at")
        events.append({
            "id": str(raw.get("id") or f"split:{ticker}:{ex_date}:{split_from}:{split_to}"),
            "symbol": ticker,
            "action_type": "split",
            "ex_date": ex_date,
            "pay_date": None,
            "availability_date": announced_date or ex_date,
            "split_from": str(split_from),
            "split_to": str(split_to),
            "cash_amount": None,
            "currency_code": None,
            "source_record": raw,
        })
    return events


def parse_dividend_payload(payload: object, expected_symbol: str, start: date, end: date) -> list[dict[str, object]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise TemporalDataIntegrityError("OHLC no devolvió una respuesta de dividendos válida.")
    events: list[dict[str, object]] = []
    for raw in payload["data"]:
        if not isinstance(raw, dict):
            raise TemporalDataIntegrityError("OHLC devolvió un dividendo inválido.")
        ticker = _symbol_to_ticker(raw.get("symbol"))
        if ticker != _symbol_to_ticker(expected_symbol):
            raise TemporalDataIntegrityError("OHLC devolvió un dividendo de otro símbolo.")
        if raw.get("action_type") != "cash_dividend" or raw.get("is_cancelled") is True:
            continue
        ex_date = _iso_date(raw.get("ex_date"), "ex_date")
        pay_date = _iso_date(raw.get("pay_date"), "pay_date")
        if ex_date is None or pay_date is None:
            raise TemporalDataIntegrityError("El dividendo requiere ex_date y pay_date.")
        if date.fromisoformat(pay_date) < date.fromisoformat(ex_date):
            raise TemporalDataIntegrityError("El pay_date del dividendo es anterior al ex_date.")
        if not start <= date.fromisoformat(ex_date) <= end and not start <= date.fromisoformat(pay_date) <= end:
            continue
        cash_amount, currency_code = _cash_amount(raw)
        declaration_date = _iso_date(raw.get("declaration_date"), "declaration_date", required=False)
        announced_date = _iso_datetime_date(raw.get("announced_at"), "announced_at")
        events.append({
            "id": str(raw.get("id") or f"dividend:{ticker}:{ex_date}:{cash_amount}"),
            "symbol": ticker,
            "action_type": "cash_dividend",
            "ex_date": ex_date,
            "pay_date": pay_date,
            "availability_date": announced_date or declaration_date or ex_date,
            "split_from": None,
            "split_to": None,
            "cash_amount": str(cash_amount),
            "currency_code": currency_code,
            "source_record": raw,
        })
    return events


def event_available_on(event: dict[str, object], knowledge_date: str) -> bool:
    available = event.get("availability_date")
    if not isinstance(available, str):
        return False
    return date.fromisoformat(available) <= date.fromisoformat(knowledge_date)


def _validate_utc_timestamp(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TemporalDataIntegrityError(f"{field} debe ser una fecha-hora ISO UTC.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise TemporalDataIntegrityError(f"{field} no es una fecha-hora ISO válida.") from exc
    if parsed.tzinfo is None:
        raise TemporalDataIntegrityError(f"{field} debe incluir zona horaria UTC.")
    return parsed.astimezone(timezone.utc).isoformat()


def _load_manifest(root: Path) -> dict[str, object]:
    path = root / "manifest.json"
    if not path.is_file():
        raise TemporalDataIntegrityError(f"No existe el manifiesto temporal: {path}.")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TemporalDataIntegrityError(f"Manifiesto temporal inválido: {path}.") from exc
    if not isinstance(manifest, dict):
        raise TemporalDataIntegrityError("El manifiesto temporal debe ser un objeto JSON.")
    for field in ("dataset_id", "dataset_version", "provider", "downloaded_at_utc", "as_of", "raw_bars_file", "corporate_actions_file", "raw_bars_sha256", "corporate_actions_sha256"):
        if not manifest.get(field):
            raise TemporalDataIntegrityError(f"Falta {field} en manifest.json.")
    _iso_date(manifest["as_of"], "as_of")
    _validate_utc_timestamp(manifest["downloaded_at_utc"], "downloaded_at_utc")
    if manifest.get("captured_at_utc") is not None:
        _validate_utc_timestamp(manifest["captured_at_utc"], "captured_at_utc")
    return manifest


def _dataset_root(root: Path | None = None) -> Path:
    if root is not None:
        return root if root.is_absolute() else Path(__file__).resolve().parent / root
    configured = Path(os.environ.get("QUANTLAB_PIT_DATA_DIR", str(DEFAULT_TEMPORAL_DIR)))
    return configured if configured.is_absolute() else Path(__file__).resolve().parent / configured


def _resolve_dataset_directory(root: Path | None = None) -> Path:
    """Resolve a direct package or the newest package below a versioned root.

    Importers write immutable packages below ``data/point_in_time`` so a new
    download cannot overwrite an earlier dataset.  Callers historically passed
    either a package directory (fixtures and explicit datasets) or the parent
    directory (the configured production location), so both forms remain
    supported.
    """
    configured_root = _dataset_root(root).resolve()
    if (configured_root / "manifest.json").is_file():
        return configured_root
    if not configured_root.is_dir():
        return configured_root

    candidates = [
        child for child in configured_root.iterdir()
        if child.is_dir() and (child / "manifest.json").is_file()
    ]
    if not candidates:
        return configured_root

    def sort_key(candidate: Path) -> tuple[str, str, str, str, str] | None:
        try:
            manifest = _load_manifest(candidate)
            raw_path = _safe_child(candidate, manifest["raw_bars_file"], "raw_bars_file")
            events_path = _safe_child(candidate, manifest["corporate_actions_file"], "corporate_actions_file")
            if sha256_file(raw_path) != manifest["raw_bars_sha256"]:
                return None
            if sha256_file(events_path) != manifest["corporate_actions_sha256"]:
                return None
            rows = _load_raw_bars(raw_path)
            _load_events(events_path)
            last_date = str(rows[-1]["date"])
            as_of = str(manifest["as_of"])
            captured = str(manifest.get("captured_at_utc", manifest["downloaded_at_utc"]))
            content = str(
                manifest.get(
                    "content_sha256",
                    hashlib.sha256((str(manifest["raw_bars_sha256"]) + str(manifest["corporate_actions_sha256"])).encode()).hexdigest(),
                )
            )
            # Last session is primary; metadata resolves verifiable ties.
            return (last_date, as_of, captured, content, candidate.name)
        except (OSError, ValueError, json.JSONDecodeError, TemporalDataIntegrityError):
            return None

    ranked = [(key, candidate) for candidate in candidates if (key := sort_key(candidate)) is not None]
    if not ranked:
        return configured_root
    return max(ranked, key=lambda item: item[0])[1]


def _dataset_directory_by_id(dataset_id: str, root: Path | None = None) -> Path:
    """Locate one immutable snapshot by manifest identity.

    This is intentionally separate from ``_resolve_dataset_directory``: model
    compatibility must load the exact historical training package, not the
    newest package below the configured root.
    """

    configured_root = _dataset_root(root).resolve()
    if (configured_root / "manifest.json").is_file():
        manifest = _load_manifest(configured_root)
        if str(manifest.get("dataset_id")) == str(dataset_id):
            return configured_root
        raise TemporalDataIntegrityError("El snapshot solicitado no coincide con el manifiesto indicado.")
    if not configured_root.is_dir():
        raise TemporalDataIntegrityError("No existe el directorio de snapshots históricos.")
    for candidate in configured_root.iterdir():
        if not candidate.is_dir() or candidate.name.startswith(".staging-"):
            continue
        try:
            manifest = _load_manifest(candidate)
            if str(manifest.get("dataset_id")) == str(dataset_id):
                return candidate
        except (OSError, ValueError, json.JSONDecodeError, TemporalDataIntegrityError):
            continue
    raise TemporalDataIntegrityError(f"No se conserva el snapshot histórico {dataset_id}.")


def _safe_child(root: Path, relative: object, field: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise TemporalDataIntegrityError(f"{field} no es una ruta válida.")
    candidate = (root / relative).resolve()
    if root.resolve() not in candidate.parents:
        raise TemporalDataIntegrityError(f"{field} sale del directorio del dataset.")
    return candidate


def _load_raw_bars(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise TemporalDataIntegrityError(f"No existe el archivo raw: {path}.")
    grouped: dict[str, dict[str, Decimal]] = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if set(reader.fieldnames or ()) != RAW_COLUMNS:
            raise TemporalDataIntegrityError("raw_bars.csv requiere date,symbol,open,high,low,close,volume.")
        for line, raw in enumerate(reader, start=2):
            day = _iso_date(raw.get("date"), f"date en fila {line}")
            assert day is not None
            parsed_day = date.fromisoformat(day)
            if parsed_day > date.today() or parsed_day.weekday() >= 5:
                raise TemporalDataIntegrityError(f"Fecha raw inválida en fila {line}: {day}.")
            ticker = _symbol_to_ticker(raw.get("symbol"))
            key = f"{day}:{ticker}"
            if key in grouped:
                raise TemporalDataIntegrityError(f"Barra raw duplicada: {key}.")
            values = {field: _decimal(raw.get(field), field) for field in ("open", "high", "low", "close")}
            if values["low"] > values["high"] or not values["low"] <= values["open"] <= values["high"] or not values["low"] <= values["close"] <= values["high"]:
                raise TemporalDataIntegrityError(f"Rango OHLC inválido en fila {line}.")
            volume = _decimal(raw.get("volume"), "volume", positive=False)
            if volume != volume.to_integral_value():
                raise TemporalDataIntegrityError(f"Volumen no entero en fila {line}.")
            grouped[key] = {"date": day, "symbol": ticker, **values, "volume": volume}

    dates = sorted({str(item["date"]) for item in grouped.values()})
    if len(dates) < MIN_OBSERVATIONS:
        raise TemporalDataIntegrityError(f"Se requieren al menos {MIN_OBSERVATIONS} sesiones raw.")
    rows: list[dict[str, object]] = []
    for day in dates:
        symbols = {str(item["symbol"]) for item in grouped.values() if item["date"] == day}
        if symbols != set(TEMPORAL_SYMBOLS):
            raise TemporalDataIntegrityError(f"La sesión {day} no contiene los tres símbolos raw.")
        rows.append({
            "date": day,
            "prices": {ticker: grouped[f"{day}:{ticker}"]["close"] for ticker in TEMPORAL_SYMBOLS},
            "volumes": {ticker: grouped[f"{day}:{ticker}"]["volume"] for ticker in TEMPORAL_SYMBOLS},
        })
    return rows


def _load_events(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise TemporalDataIntegrityError(f"No existe el archivo de eventos: {path}.")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TemporalDataIntegrityError(f"Eventos corporativos inválidos: {path}.") from exc
    events = payload.get("events") if isinstance(payload, dict) else payload
    if not isinstance(events, list):
        raise TemporalDataIntegrityError("corporate_actions.json requiere una lista events.")
    normalized: list[dict[str, object]] = []
    identifiers: set[str] = set()
    for event in events:
        if not isinstance(event, dict):
            raise TemporalDataIntegrityError("Evento corporativo inválido.")
        identifier = str(event.get("id") or "")
        if not identifier or identifier in identifiers:
            raise TemporalDataIntegrityError("Cada evento requiere un id único.")
        ticker = _symbol_to_ticker(event.get("symbol"))
        action_type = event.get("action_type")
        ex_date = _iso_date(event.get("ex_date"), "ex_date")
        assert ex_date is not None
        availability_date = _iso_date(event.get("availability_date"), "availability_date")
        if not availability_date:
            raise TemporalDataIntegrityError(f"Disponibilidad no demostrada para el evento {identifier}.")
        if action_type == "split":
            split_from = _decimal(event.get("split_from"), "split_from")
            split_to = _decimal(event.get("split_to"), "split_to")
            normalized_event = {
                "id": identifier, "symbol": ticker, "action_type": action_type,
                "ex_date": ex_date, "pay_date": None, "availability_date": availability_date,
                "split_from": str(split_from), "split_to": str(split_to),
                "cash_amount": None, "currency_code": None,
            }
        elif action_type == "cash_dividend":
            pay_date = _iso_date(event.get("pay_date"), "pay_date")
            assert pay_date is not None
            if date.fromisoformat(pay_date) < date.fromisoformat(ex_date):
                raise TemporalDataIntegrityError(f"pay_date anterior a ex_date en {identifier}.")
            cash_amount = _decimal(event.get("cash_amount"), "cash_amount", positive=False)
            normalized_event = {
                "id": identifier, "symbol": ticker, "action_type": action_type,
                "ex_date": ex_date, "pay_date": pay_date, "availability_date": availability_date,
                "split_from": None, "split_to": None,
                "cash_amount": str(cash_amount), "currency_code": event.get("currency_code"),
            }
        else:
            raise TemporalDataIntegrityError(f"Tipo de evento no soportado: {action_type}.")
        normalized.append(normalized_event)
        identifiers.add(identifier)
    return sorted(normalized, key=lambda event: (str(event["ex_date"]), str(event["id"])))


def temporal_dataset_info(root: Path | None = None) -> dict[str, object]:
    directory = _resolve_dataset_directory(root)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        return {
            "dataset": TEMPORAL_DATASET_KEY,
            "available": False,
            "path": str(directory),
            "provider": "OHLC.io",
            "symbols": list(TEMPORAL_SYMBOLS),
            "price_basis": "raw OHLCV",
            "point_in_time_safe": False,
            "point_in_time_status": "not_available",
            "notes": "Requiere un paquete raw versionado con eventos corporativos; no se generan datos automáticamente.",
        }
    try:
        return load_temporal_dataset(directory).metadata
    except TemporalDataIntegrityError as exc:
        return {
            "dataset": TEMPORAL_DATASET_KEY,
            "available": False,
            "path": str(directory),
            "provider": "OHLC.io",
            "symbols": list(TEMPORAL_SYMBOLS),
            "price_basis": "raw OHLCV",
            "point_in_time_safe": False,
            "point_in_time_status": "invalid",
            "notes": str(exc),
        }


def load_temporal_dataset(root: Path | None = None) -> TemporalDataset:
    directory = _resolve_dataset_directory(root)
    manifest = _load_manifest(directory)
    raw_path = _safe_child(directory, manifest["raw_bars_file"], "raw_bars_file")
    events_path = _safe_child(directory, manifest["corporate_actions_file"], "corporate_actions_file")
    if sha256_file(raw_path) != manifest["raw_bars_sha256"]:
        raise TemporalDataIntegrityError("El hash de raw_bars.csv no coincide con manifest.json.")
    if sha256_file(events_path) != manifest["corporate_actions_sha256"]:
        raise TemporalDataIntegrityError("El hash de corporate_actions.json no coincide con manifest.json.")
    if manifest.get("content_sha256"):
        schema = str(manifest.get("schema_version", manifest.get("dataset_version", "")))
        expected_content = hashlib.sha256(
            f"{schema}:{manifest['raw_bars_sha256']}:{manifest['corporate_actions_sha256']}".encode("ascii")
        ).hexdigest()
        if expected_content != manifest["content_sha256"]:
            raise TemporalDataIntegrityError("El content_sha256 no coincide con manifest.json.")
    rows = _load_raw_bars(raw_path)
    events = _load_events(events_path)
    declared_safe = manifest.get("point_in_time_safe") is True
    complete_availability = all(event.get("availability_date") for event in events)
    point_in_time_safe = declared_safe and complete_availability and manifest.get("as_of_method") == "knowledge_cutoff_per_decision"
    metadata = {
        "dataset": TEMPORAL_DATASET_KEY,
        "available": True,
        "path": str(directory),
        "dataset_id": manifest["dataset_id"],
        "dataset_version": manifest["dataset_version"],
        "schema_version": manifest.get("schema_version", manifest["dataset_version"]),
        "provider": manifest["provider"],
        "provider_id": manifest.get("provider_id", str(manifest["provider"]).lower()),
        "source": manifest.get("source", "OHLC.io"),
        "downloaded_at_utc": manifest["downloaded_at_utc"],
        "captured_at_utc": manifest.get("captured_at_utc", manifest["downloaded_at_utc"]),
        "as_of": manifest["as_of"],
        "history_start": manifest.get("history_start", rows[0]["date"]),
        "history_end": manifest.get("history_end", rows[-1]["date"]),
        "first_date": rows[0]["date"],
        "last_date": rows[-1]["date"],
        "observations": len(rows),
        "symbols": list(TEMPORAL_SYMBOLS),
        "sha256": hashlib.sha256((manifest["raw_bars_sha256"] + manifest["corporate_actions_sha256"]).encode()).hexdigest(),
        "content_sha256": manifest.get(
            "content_sha256",
            hashlib.sha256((manifest["raw_bars_sha256"] + manifest["corporate_actions_sha256"]).encode()).hexdigest(),
        ),
        "raw_bars_sha256": manifest["raw_bars_sha256"],
        "corporate_actions_sha256": manifest["corporate_actions_sha256"],
        "event_count": len(events),
        "price_basis": "raw OHLCV",
        "corporate_actions": "Eventos separados; splits y dividendos no están incluidos en el precio raw.",
        "point_in_time_safe": point_in_time_safe,
        "point_in_time_status": "verified" if point_in_time_safe else "as_of_bounded_not_proven",
        "point_in_time_warning": manifest.get(
            "point_in_time_warning",
            "OHLC.io limita la disponibilidad temporal de anuncios; este paquete no demuestra point-in-time completo.",
        ),
        "stale": False,
        "stale_days": 0,
        "notes": manifest.get("notes", "Dataset raw local; no es cotización en vivo."),
    }
    return TemporalDataset(rows=rows, events=events, metadata=metadata, symbols=TEMPORAL_SYMBOLS)


def load_temporal_dataset_snapshot(dataset_id: str, root: Path | None = None) -> TemporalDataset:
    """Load exactly the snapshot named by its manifest ``dataset_id``."""

    if not isinstance(dataset_id, str) or not dataset_id.strip():
        raise TemporalDataIntegrityError("El identificador del snapshot histórico es obligatorio.")
    directory = _dataset_directory_by_id(dataset_id, root)
    return load_temporal_dataset(directory)
