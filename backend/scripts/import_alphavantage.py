"""Importa precios diarios ajustados desde Alpha Vantage a un CSV local.

Requiere una API key autorizada en ``ALPHAVANTAGE_API_KEY``. La API key nunca
se incluye en el código ni se imprime. La serie ``TIME_SERIES_DAILY_ADJUSTED``
puede estar sujeta al plan contratado; si el proveedor devuelve un mensaje de
acceso, el script falla sin crear archivos parciales.
"""
from __future__ import annotations

import csv
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from historical import TICKERS, load_prices, sha256_file  # noqa: E402

API_BASE = "https://www.alphavantage.co/query"
START_DATE = os.environ.get("QUANTLAB_HISTORY_START", "2023-01-01")


def _request(symbol: str, key: str) -> dict[str, object]:
    params = {
        "function": "TIME_SERIES_DAILY_ADJUSTED",
        "symbol": symbol,
        "outputsize": "full",
        "datatype": "json",
        "apikey": key,
    }
    request = urllib.request.Request(
        f"{API_BASE}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": "QuantLabAI-educational/0.3.3"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = response.read(20_000_000).decode("utf-8-sig", errors="replace")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"No fue posible consultar Alpha Vantage para {symbol}: {type(exc).__name__}") from exc
    try:
        parsed = json.loads(payload)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Alpha Vantage no devolvió JSON válido para {symbol}.") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"Respuesta inesperada de Alpha Vantage para {symbol}.")
    for key_name in ("Error Message", "Note", "Information"):
        if key_name in parsed:
            raise RuntimeError(f"Alpha Vantage rechazó {symbol}: {key_name}.")
    if "Time Series (Daily)" not in parsed or not isinstance(parsed["Time Series (Daily)"], dict):
        raise RuntimeError(f"Alpha Vantage no devolvió serie diaria ajustada para {symbol}; revisa el plan y la API key.")
    return parsed


def parse_series(payload: dict[str, object], symbol: str) -> tuple[dict[str, float], bool]:
    raw_series = payload.get("Time Series (Daily)")
    if not isinstance(raw_series, dict):
        raise ValueError(f"Serie diaria ausente para {symbol}.")
    values: dict[str, float] = {}
    has_actions = False
    for raw_date, raw_values in raw_series.items():
        if not isinstance(raw_date, str) or not isinstance(raw_values, dict):
            raise ValueError(f"Fila inválida para {symbol}.")
        current = date.fromisoformat(raw_date)
        if current < date.fromisoformat(START_DATE) or current > date.today():
            continue
        adjusted = raw_values.get("5. adjusted close")
        if adjusted is None:
            raise ValueError(f"Falta adjusted close para {symbol} en {raw_date}.")
        price = float(adjusted)
        if price <= 0 or price != price or price == float("inf"):
            raise ValueError(f"Precio ajustado inválido para {symbol} en {raw_date}.")
        if float(raw_values.get("7. dividend amount", 0)) != 0 or float(raw_values.get("8. split coefficient", 1)) != 1:
            has_actions = True
        values[current.isoformat()] = price
    if len(values) < 25:
        raise ValueError(f"Alpha Vantage devolvió solo {len(values)} observaciones para {symbol}.")
    return values, has_actions


def main() -> None:
    key = os.environ.get("ALPHAVANTAGE_API_KEY")
    if not key:
        raise RuntimeError("Falta ALPHAVANTAGE_API_KEY; no se solicitaron datos ni se creó ningún archivo.")
    series: dict[str, dict[str, float]] = {}
    actions: dict[str, bool] = {}
    for symbol in TICKERS:
        values, had_actions = parse_series(_request(symbol, key), symbol)
        series[symbol] = values
        actions[symbol] = had_actions
    common = sorted(set.intersection(*(set(values) for values in series.values())))
    if len(common) < 25:
        raise RuntimeError("Los tres activos no tienen suficientes días comunes.")

    destination = ROOT / "data" / "prices.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".csv.part")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", *TICKERS])
        for day in common:
            writer.writerow([day, *(series[symbol][day] for symbol in TICKERS)])
    try:
        loaded = load_prices(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(destination)
    metadata = {
        "provider": "Alpha Vantage",
        "source": API_BASE,
        "documentation": "https://www.alphavantage.co/documentation/",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbols": list(TICKERS),
        "observations": len(loaded),
        "first_date": loaded[0]["date"],
        "last_date": loaded[-1]["date"],
        "dataset_sha256": sha256_file(destination),
        "price_basis": "adjusted_close",
        "corporate_actions": "provider adjusted close; action fields were inspected; dividends/splits are not separately modeled",
        "action_observed": actions,
        "notes": "Datos diarios ajustados; no son precios en vivo ni condiciones de ejecución.",
    }
    (ROOT / "data" / "source.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CSV validado: {len(loaded)} fechas comunes, desde {loaded[0]['date']} hasta {loaded[-1]['date']}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print(f"No se importaron datos: {exc}", file=sys.stderr)
        sys.exit(1)
