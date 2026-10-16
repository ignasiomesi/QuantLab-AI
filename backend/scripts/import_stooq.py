"""Importa cierres diarios de tres símbolos a un CSV local para backtesting educativo.

Proveedor: Stooq. Dependiendo de sus condiciones puede ser necesaria una API key.
No envía órdenes ni requiere credenciales de una cuenta de inversión.
"""
from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from historical import TICKERS, load_prices, sha256_file  # noqa: E402

SOURCE_SYMBOLS = {"AAPL": "aapl.us", "MSFT": "msft.us", "NVDA": "nvda.us"}
API_BASE = "https://stooq.com/q/d/l/"
START_DATE = os.environ.get("QUANTLAB_HISTORY_START", "2023-01-01")


def parse_remote_csv(raw: str, symbol: str) -> dict[str, float]:
    if "requires JavaScript" in raw or "verify your browser" in raw:
        raise ValueError(
            f"Stooq devolvió una verificación web para {symbol}; no se recibió CSV. "
            "Se necesita una API key autorizada o un CSV exportado legalmente."
        )
    reader = csv.DictReader(io.StringIO(raw))
    required = {"Date", "Close"}
    if not reader.fieldnames or not required.issubset(reader.fieldnames):
        raise ValueError(f"Stooq no devolvió un CSV válido para {symbol}; quizás requiere una clave o se excedió el límite de consultas.")
    result = {}
    for row in reader:
        d = date.fromisoformat(row["Date"]).isoformat()
        if d in result:
            raise ValueError(f"Fecha duplicada para {symbol}: {d}")
        price = float(row["Close"])
        if not 0 < price < float('inf'):
            raise ValueError(f"Precio inválido para {symbol} en {d}")
        result[d] = price
    if len(result) < 25:
        raise ValueError(f"Stooq devolvió solo {len(result)} días para {symbol}")
    return result


def download(symbol: str, key: str | None) -> dict[str, float]:
    params = {"s": SOURCE_SYMBOLS[symbol], "i": "d", "d1": START_DATE.replace("-", ""), "d2": date.today().strftime("%Y%m%d")}
    if key:
        # El endpoint documenta `apikey` como parámetro de consulta. No se imprime
        # la URL para evitar exponer el secreto en mensajes del proceso.
        params["apikey"] = key
    uri = f"{API_BASE}?{urllib.parse.urlencode(params)}"
    headers = {"User-Agent": "QuantLabAI-educational/0.3.3"}
    request = urllib.request.Request(uri, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            payload = response.read(8_000_000).decode("utf-8-sig", errors="replace")
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"No fue posible consultar Stooq para {symbol}: {type(exc).__name__}") from exc
    return parse_remote_csv(payload, symbol)


def main():
    key = os.environ.get("STOOQ_API_KEY")
    series = {}
    for i, symbol in enumerate(TICKERS):
        print(f"Descargando {symbol}...")
        series[symbol] = download(symbol, key)
        if i < len(TICKERS) - 1:
            time.sleep(1)
    common = sorted(set.intersection(*(set(prices) for prices in series.values())))
    if len(common) < 25:
        raise RuntimeError("Los tres activos no tienen suficientes días comunes.")
    destination = ROOT / "data" / "prices.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(".csv.part")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", *TICKERS])
        for day in common:
            writer.writerow([day, *(series[s][day] for s in TICKERS)])
    try:
        loaded = load_prices(tmp)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    tmp.replace(destination)
    dataset_hash = sha256_file(destination)
    meta = {
        "provider": "Stooq", "source": "https://stooq.com/q/d/l/", "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "symbols": SOURCE_SYMBOLS, "observations": len(loaded), "first_date": loaded[0]["date"], "last_date": loaded[-1]["date"],
        "dataset_sha256": dataset_hash,
        "price_basis": "provider_close",
        "corporate_actions": "not adjusted by this importer; dividends excluded; verify provider semantics",
        "notes": "Cierres históricos; no incluyen las condiciones reales de ejecución ni retorno por dividendos.",
    }
    (ROOT / "data" / "source.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"CSV validado: {len(loaded)} fechas comunes, desde {common[0]} hasta {common[-1]}")
    print(f"Guardado en {destination}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print(f"No se importaron datos: {exc}", file=sys.stderr)
        sys.exit(1)
