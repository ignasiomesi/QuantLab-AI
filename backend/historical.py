"""Importa cierres históricos locales para una simulación de solo lectura.

Formato: date,AAPL,MSFT,NVDA  (sin acceso a brókeres).
No incluye precios inventados ni descarga automáticamente durante un backtest.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

from config import load_backend_env

load_backend_env()

TICKERS = ("AAPL", "MSFT", "NVDA")
MIN_OBSERVATIONS = 25


def load_prices(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(
            f"No existe {path}. Primero importa un archivo de precios "
            "reales según backend/data/README.md."
        )

    days = []
    seen = set()
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or set(reader.fieldnames) != {"date", *TICKERS}:
            raise ValueError("CSV inválido: columnas requeridas date,AAPL,MSFT,NVDA.")
        for line, row in enumerate(reader, start=2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Fila {line}: cantidad incorrecta de columnas.")
            try:
                d = date.fromisoformat(row["date"])
                prices = {s: float(row[s]) for s in TICKERS}
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Fila {line}: fecha o precio inválido.") from exc
            if d > date.today():
                raise ValueError(f"Fila {line}: no se permiten fechas futuras.")
            if d.weekday() >= 5:
                raise ValueError(f"Fila {line}: fecha no corresponde a un día bursátil.")
            if d in seen:
                raise ValueError(f"Fila {line}: fecha duplicada.")
            if any(not math.isfinite(value) or value <= 0 for value in prices.values()):
                raise ValueError(f"Fila {line}: los precios deben ser positivos y finitos.")
            seen.add(d)
            days.append({"date": d.isoformat(), "prices": prices})

    if len(days) < MIN_OBSERVATIONS:
        raise ValueError(f"Se requieren al menos {MIN_OBSERVATIONS} días comunes de cotización.")
    if days != sorted(days, key=lambda r: r["date"]):
        raise ValueError("El CSV debe estar ordenado cronológicamente.")
    return days


def sha256_file(path: Path) -> str:
    """Calcula la identidad del dataset sin cargarlo completo en memoria."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_dataset(path: Path) -> dict[str, object]:
    """Valida un CSV y devuelve procedencia e identidad reproducible."""

    rows = load_prices(path)
    metadata_path = path.with_name("source.json")
    source: dict[str, object] = {}
    if metadata_path.is_file():
        try:
            loaded = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Metadatos inválidos: {metadata_path}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"Metadatos inválidos: {metadata_path}")
        source = loaded

    digest = sha256_file(path)
    declared_hash = source.get("dataset_sha256")
    if declared_hash and declared_hash != digest:
        raise ValueError("El hash SHA-256 del CSV no coincide con source.json.")

    age_days = max(0, (date.today() - date.fromisoformat(rows[-1]["date"])).days)
    stale = age_days > 10
    price_basis = source.get("price_basis", "Cierre del proveedor; verificar ajustes corporativos")
    adjustment = source.get("adjustment")
    adjusted_basis = "adjusted" in str(price_basis).lower() or "total_return" in str(price_basis).lower()
    adjusted_mode = str(adjustment).lower() in {"split", "total_return"}
    retrospective_adjustment = bool(source.get("adjustment_lookahead", adjusted_basis or adjusted_mode))
    point_in_time_safe = bool(source.get("point_in_time_safe", not retrospective_adjustment))
    point_in_time_warning = source.get("point_in_time_warning")
    if retrospective_adjustment and not point_in_time_warning:
        point_in_time_warning = (
            "Los precios ajustados por splits/dividendos usan factores retrospectivos "
            "del proveedor; no representan necesariamente el precio ejecutable conocido "
            "en cada fecha."
        )
    downloaded_at = source.get("downloaded_at_utc")
    if downloaded_at:
        try:
            downloaded_at = datetime.fromisoformat(str(downloaded_at).replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()
        except ValueError as exc:
            raise ValueError("downloaded_at_utc inválido en source.json.") from exc

    return {
        "dataset": "HISTORICAL_CSV",
        "available": True,
        "path": str(path),
        "provider": source.get("provider", "Fuente no declarada"),
        "source": source.get("source", "No declarada"),
        "downloaded_at_utc": downloaded_at,
        "first_date": rows[0]["date"],
        "last_date": rows[-1]["date"],
        "observations": len(rows),
        "symbols": list(TICKERS),
        "sha256": digest,
        "price_basis": price_basis,
        "corporate_actions": source.get("corporate_actions", "No incluidos; no es retorno total"),
        "adjustment": adjustment,
        "factor_set_versions": source.get("factor_set_versions", {}),
        "quantity_basis": source.get(
            "quantity_basis",
            "Unidades equivalentes sobre precios ajustados; no es un libro de acciones corporativas.",
        ),
        "point_in_time_safe": point_in_time_safe,
        "adjustment_lookahead": retrospective_adjustment,
        "point_in_time_warning": point_in_time_warning,
        "notes": source.get("notes", "Datos históricos; no son cotizaciones en vivo."),
        "stale": stale,
        "stale_days": age_days,
    }
