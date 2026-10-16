"""Importa barras EOD ajustadas de OHLC.io para el laboratorio.

Este adaptador solo prepara datos locales para backtesting. No envía órdenes ni
se conecta a un broker. Requiere una clave creada por el usuario en
``OHLC_API_KEY``; la clave nunca se escribe en los archivos de datos ni se
imprime en los mensajes del proceso.

El modo ``total_return`` de OHLC.io incluye ajustes por splits y dividendos.
El importador rechaza respuestas sin ese modo, filas mezcladas, precios
inválidos y respuestas que no puedan verificarse. No genera datos sintéticos.
"""
from __future__ import annotations

import csv
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import get_config, require_config  # noqa: E402
from historical import TICKERS, load_prices, sha256_file  # noqa: E402

API_BASE = "https://api.ohlc.io"
EOD_ENDPOINT = f"{API_BASE}/v1/eod"
ADJUSTMENT = "total_return"
MAX_PAGE_SIZE = 500
MAX_PAGES = 20
SOURCE_SYMBOLS = {symbol: f"XNAS:{symbol}" for symbol in TICKERS}
DEFAULT_START = "2023-01-01"


def _requested_dates() -> tuple[date, date]:
    start_raw = get_config("QUANTLAB_HISTORY_START", DEFAULT_START)
    end_raw = get_config("QUANTLAB_HISTORY_END", date.today().isoformat())
    try:
        start = date.fromisoformat(start_raw)
        end = date.fromisoformat(end_raw)
    except ValueError as exc:
        raise RuntimeError("QUANTLAB_HISTORY_START/END debe usar YYYY-MM-DD.") from exc
    if start > end:
        raise RuntimeError("La fecha inicial no puede ser posterior a la fecha final.")
    if end > date.today():
        raise RuntimeError("QUANTLAB_HISTORY_END no puede estar en el futuro.")
    return start, end


def _decimal(value: object, field: str, symbol: str, day: str, *, positive: bool) -> Decimal:
    if not isinstance(value, str):
        raise ValueError(f"OHLC devolvió {field} no decimal para {symbol} en {day}.")
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"OHLC devolvió {field} inválido para {symbol} en {day}.") from exc
    if not number.is_finite() or (positive and number <= 0) or (not positive and number < 0):
        raise ValueError(f"OHLC devolvió {field} fuera de rango para {symbol} en {day}.")
    return number


def _validate_row(row: object, expected_symbol: str, adjustment: str) -> tuple[str, Decimal, int]:
    if not isinstance(row, dict):
        raise ValueError(f"OHLC devolvió una fila inválida para {expected_symbol}.")
    symbol = row.get("symbol")
    if symbol != expected_symbol:
        raise ValueError(f"OHLC devolvió el símbolo {symbol!r} cuando se esperaba {expected_symbol}.")
    raw_day = row.get("date")
    if not isinstance(raw_day, str):
        raise ValueError(f"OHLC devolvió una fecha inválida para {expected_symbol}.")
    try:
        current = date.fromisoformat(raw_day)
    except ValueError as exc:
        raise ValueError(f"OHLC devolvió una fecha inválida para {expected_symbol}.") from exc
    if current > date.today() or current.weekday() >= 5:
        raise ValueError(f"OHLC devolvió una fecha no operativa o futura: {raw_day}.")

    if row.get("adjustment") != adjustment:
        raise ValueError(
            f"OHLC devolvió ajuste {row.get('adjustment')!r} para {expected_symbol}; "
            f"se requiere {adjustment!r}."
        )
    factor_version = row.get("factor_set_version")
    if not isinstance(factor_version, int) or factor_version <= 0:
        raise ValueError(f"OHLC no identificó el factor de ajuste para {expected_symbol} en {raw_day}.")

    values = {
        field: _decimal(row.get(field), field, expected_symbol, raw_day, positive=True)
        for field in ("open", "high", "low", "close")
    }
    if values["low"] > values["high"]:
        raise ValueError(f"OHLC tiene low > high para {expected_symbol} en {raw_day}.")
    if not values["low"] <= values["open"] <= values["high"]:
        raise ValueError(f"OHLC tiene open fuera del rango diario para {expected_symbol} en {raw_day}.")
    if not values["low"] <= values["close"] <= values["high"]:
        raise ValueError(f"OHLC tiene close fuera del rango diario para {expected_symbol} en {raw_day}.")

    volume = row.get("volume")
    if volume is not None:
        volume_number = _decimal(volume, "volume", expected_symbol, raw_day, positive=False)
        if volume_number != volume_number.to_integral_value():
            raise ValueError(f"OHLC devolvió volumen fraccionario para {expected_symbol} en {raw_day}.")
    return current.isoformat(), values["close"], factor_version


def parse_eod_payload(
    payload: object,
    expected_symbol: str,
    start: date,
    end: date,
    adjustment: str = ADJUSTMENT,
) -> tuple[dict[str, Decimal], set[int]]:
    """Valida una página JSON de OHLC y conserva cierres exactos en Decimal."""

    if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
        raise ValueError(f"OHLC no devolvió una respuesta EOD válida para {expected_symbol}.")
    values: dict[str, Decimal] = {}
    factor_versions: set[int] = set()
    for row in payload["data"]:
        day, close, factor_version = _validate_row(row, expected_symbol, adjustment)
        current = date.fromisoformat(day)
        if current < start or current > end:
            raise ValueError(f"OHLC devolvió una fila fuera del rango solicitado: {day}.")
        if day in values:
            raise ValueError(f"OHLC devolvió una fecha duplicada para {expected_symbol}: {day}.")
        values[day] = close
        factor_versions.add(factor_version)
    return values, factor_versions


def _request_json(
    symbol: str,
    key: str,
    start: date,
    end: date,
    cursor: str | None = None,
) -> dict[str, object]:
    params = {
        "symbols": SOURCE_SYMBOLS[symbol],
        "from": start.isoformat(),
        "to": end.isoformat(),
        "adjustment": ADJUSTMENT,
        "order": "asc",
        "limit": str(MAX_PAGE_SIZE),
    }
    if cursor:
        params["cursor"] = cursor
    request = urllib.request.Request(
        f"{EOD_ENDPOINT}?{urllib.parse.urlencode(params)}",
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
            403: "historial no autorizado por la cuenta o el plan (history-not-entitled)",
            429: "límite de solicitudes o créditos alcanzado",
        }
        detail = messages.get(exc.code, f"HTTP {exc.code}")
        raise RuntimeError(f"OHLC rechazó la consulta de {symbol}: {detail}.") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"No fue posible consultar OHLC para {symbol}: {type(exc).__name__}.") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"OHLC no devolvió JSON válido para {symbol}.") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"OHLC devolvió una respuesta inesperada para {symbol}.")
    return parsed


def download_symbol(symbol: str, key: str, start: date, end: date) -> tuple[dict[str, Decimal], set[int]]:
    values: dict[str, Decimal] = {}
    factor_versions: set[int] = set()
    cursor: str | None = None
    for _ in range(MAX_PAGES):
        payload = _request_json(symbol, key, start, end, cursor)
        page, page_factors = parse_eod_payload(payload, SOURCE_SYMBOLS[symbol], start, end)
        for day, close in page.items():
            if day in values:
                raise ValueError(f"OHLC repitió la fecha {day} para {symbol} entre páginas.")
            values[day] = close
        factor_versions.update(page_factors)
        meta = payload.get("meta")
        if not isinstance(meta, dict):
            raise RuntimeError(f"OHLC no devolvió metadatos de paginación para {symbol}.")
        cursor_value = meta.get("next_cursor")
        if cursor_value is None:
            break
        if not isinstance(cursor_value, str) or not cursor_value:
            raise RuntimeError(f"OHLC devolvió un cursor de paginación inválido para {symbol}.")
        cursor = cursor_value
    else:
        raise RuntimeError(f"OHLC superó el máximo de {MAX_PAGES} páginas para {symbol}.")
    if len(values) < 25:
        raise RuntimeError(f"OHLC devolvió solo {len(values)} observaciones para {symbol}.")
    return values, factor_versions


def _write_dataset(series: dict[str, dict[str, Decimal]], factors: dict[str, list[int]], destination: Path) -> None:
    common = sorted(set.intersection(*(set(values) for values in series.values())))
    if len(common) < 25:
        raise RuntimeError("OHLC no dejó al menos 25 días comunes para los tres activos.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and os.environ.get("QUANTLAB_ALLOW_DATA_REPLACE") != "1":
        raise RuntimeError(
            f"Ya existe {destination}; no se sobrescribirá. Respáldalo y establece "
            "QUANTLAB_ALLOW_DATA_REPLACE=1 solo si autorizas reemplazarlo."
        )
    temporary_csv = destination.with_suffix(".csv.part")
    temporary_meta = destination.with_name("source.json.part")
    with temporary_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", *TICKERS])
        for day in common:
            writer.writerow([day, *(str(series[symbol][day]) for symbol in TICKERS)])

    try:
        loaded = load_prices(temporary_csv)
        metadata = {
            "provider": "OHLC.io",
            "source": EOD_ENDPOINT,
            "documentation": "https://ohlc.io/docs/daily-bars",
            "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
            "symbols": SOURCE_SYMBOLS,
            "requested_from": common[0],
            "requested_to": common[-1],
            "observations": len(loaded),
            "first_date": loaded[0]["date"],
            "last_date": loaded[-1]["date"],
            "adjustment": ADJUSTMENT,
            "factor_set_versions": factors,
            "price_basis": "OHLC total_return close",
            "quantity_basis": "Unidades equivalentes sobre precios ajustados; no es un libro de acciones corporativas.",
            "point_in_time_safe": False,
            "adjustment_lookahead": True,
            "point_in_time_warning": (
                "Los precios total_return usan factores retrospectivos de OHLC.io; "
                "no representan necesariamente el precio ejecutable conocido en cada fecha."
            ),
            "corporate_actions": "OHLC total_return: splits y dividendos incluidos en los cierres ajustados",
            "license_note": "El plan Free de OHLC.io es para uso personal; verificar los términos vigentes antes de redistribuir datos.",
            "dataset_sha256": sha256_file(temporary_csv),
            "notes": "Barras EOD autenticadas por Bearer; no son cotizaciones en vivo ni condiciones de ejecución.",
        }
        temporary_meta.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_csv.replace(destination)
        temporary_meta.replace(destination.with_name("source.json"))
    except Exception:
        temporary_csv.unlink(missing_ok=True)
        temporary_meta.unlink(missing_ok=True)
        raise
    print(f"CSV OHLC validado: {len(loaded)} fechas comunes, desde {common[0]} hasta {common[-1]}")
    print(f"Guardado en {destination}")


def main() -> None:
    key = require_config("OHLC_API_KEY")
    start, end = _requested_dates()
    series: dict[str, dict[str, Decimal]] = {}
    factors: dict[str, list[int]] = {}
    for symbol in TICKERS:
        print(f"Consultando OHLC para {symbol}...")
        values, versions = download_symbol(symbol, key, start, end)
        series[symbol] = values
        factors[symbol] = sorted(versions)
    _write_dataset(series, factors, ROOT / "data" / "prices.csv")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError) as exc:
        print(f"No se importaron datos OHLC: {exc}", file=sys.stderr)
        sys.exit(1)
