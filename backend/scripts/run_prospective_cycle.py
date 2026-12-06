"""Run one complete, idempotent prospective cycle.

Order:
1. Probe OHLC.io for recent raw EOD bars without exposing the API key.
2. Import a new immutable package only when a completed session is available.
3. Evaluate pending forecasts against confirmed observations.
4. Generate forecasts only for existing models compatible with the package.
5. Leave the frontend to read the same persistent registry.

This script does not create a Windows Task Scheduler task and never retrains
models or connects to a broker.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, time, timedelta, timezone
import json
import logging
import msvcrt
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter, sleep
from typing import Any, Iterator
from uuid import uuid4

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import load_backend_env, require_config  # noqa: E402
from dataset_compatibility import check_logistic_compatibility  # noqa: E402
from main import AgentForecastRequest, agent_forecast  # noqa: E402
from market_calendar import is_nyse_session  # noqa: E402
from ml_agent import available_models, load_model  # noqa: E402
from ml_evaluation_store import forecast_metrics, save_cycle  # noqa: E402
from ml_memory import get_manual_model_selection, list_model_versions  # noqa: E402
from prospective import current_new_york_datetime, evaluate_pending_forecasts  # noqa: E402
from scripts.import_ohlc_point_in_time import download_raw_bars  # noqa: E402
from ml_store import artifact_path  # noqa: E402
from temporal_data import load_temporal_dataset  # noqa: E402
from prospective_family_lock import process_lock as family_process_lock  # noqa: E402


LOCK_PATH = ROOT / "data" / "prospective-cycle.lock"
LOG_PATH = ROOT / "data" / "prospective-cycle.log"
IMPORTER = ROOT / "scripts" / "import_ohlc_point_in_time.py"
SYMBOLS = ("AAPL", "MSFT", "NVDA")


def _operational_models(
    models: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Return only one explicitly canonical model per operational symbol.

    ``available_models`` remains the research inventory.  The scheduled
    runner uses the independent model registry and manual selections to avoid
    turning an alternative artifact into a live prospective forecast.  If a
    symbol is ambiguous or its manual selection is invalid, execution is
    blocked for that symbol rather than choosing an implicit winner.
    """

    inventory = list(models if models is not None else available_models())
    by_id = {str(item.get("model_id")): item for item in inventory if item.get("model_id")}
    registry = list_model_versions(role="CHAMPION", limit=500)
    active_by_symbol: dict[str, list[dict[str, Any]]] = {symbol: [] for symbol in SYMBOLS}
    for record in registry:
        symbol = str(record.get("symbol", "")).upper()
        if symbol in active_by_symbol and str(record.get("lifecycle")) == "ACTIVE":
            active_by_symbol[symbol].append(record)

    selected_ids: set[str] = set()
    skipped_ids: set[str] = set()
    selected: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    decisions_by_symbol: dict[str, tuple[str, str | None]] = {}
    for symbol in SYMBOLS:
        candidates = active_by_symbol[symbol]
        manual = get_manual_model_selection(symbol)
        if manual:
            manual_id = str(manual.get("model_id") or "")
            chosen = next((item for item in candidates if str(item.get("model_id")) == manual_id), None)
            reason = "invalid_manual_selection" if chosen is None else None
        elif len(candidates) == 1:
            chosen = candidates[0]
            reason = None
        else:
            chosen = None
            reason = "missing_active_champion" if not candidates else "ambiguous_active_champions"
        decisions_by_symbol[symbol] = (reason or "", str(chosen.get("model_id")) if chosen else None)
        if chosen is None:
            for item in inventory:
                if str(item.get("symbol", "")).upper() == symbol:
                    skipped.append({
                        "symbol": symbol,
                        "model_id": str(item.get("model_id", "")),
                        "reason": reason or "canonical_model_not_selected",
                        "reason_code": "canonical_model_blocked",
                    })
                    skipped_ids.add(str(item.get("model_id", "")))
            continue
        model_id = str(chosen.get("model_id"))
        if model_id not in by_id:
            skipped.append({
                "symbol": symbol,
                "model_id": model_id,
                "reason": "El Champion canónico no tiene metadatos de artefacto disponibles.",
                "reason_code": "canonical_artifact_missing",
            })
            skipped_ids.add(model_id)
            continue
        selected_ids.add(model_id)
        selected.append({**dict(by_id[model_id]), **dict(chosen)})

    for item in inventory:
        model_id = str(item.get("model_id", ""))
        if not model_id or model_id in selected_ids or model_id in skipped_ids:
            continue
        symbol = str(item.get("symbol", "")).upper()
        if symbol not in active_by_symbol:
            continue
        reason, chosen_id = decisions_by_symbol[symbol]
        skipped.append({
            "symbol": symbol,
            "model_id": model_id,
            "reason": "No es el modelo Champion canónico de operación." if chosen_id else (reason or "canonical_model_not_selected"),
            "reason_code": "non_canonical_operational_model" if chosen_id else "canonical_model_blocked",
        })
    return selected, skipped


def _model_compatibility(model_record: dict[str, object], dataset) -> dict[str, object]:
    try:
        metadata, model = load_model(str(model_record["model_id"]))
        payload = joblib.load(artifact_path(str(model_record["model_id"])))
        return check_logistic_compatibility(
            metadata=metadata,
            model=model,
            payload=payload if isinstance(payload, dict) else {},
            inference_dataset=dataset,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        return {
            "status": "not_demonstrable",
            "compatible": False,
            "reason": "El artefacto del modelo no pudo validarse para el snapshot actual.",
            "reason_code": "model_validation_failed",
        }


@contextmanager
def _local_process_lock() -> Iterator[None]:
    """Prevent two scheduled invocations from running at the same time."""

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    handle = LOCK_PATH.open("a+", encoding="ascii")
    try:
        handle.seek(0)
        if handle.read(1) == "":
            handle.seek(0)
            handle.write("0")
            handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        handle.close()
        raise RuntimeError("Ya existe otra ejecución del ciclo prospectivo.") from exc
    try:
        yield
    finally:
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            handle.close()


@contextmanager
def process_lock() -> Iterator[None]:
    """Lock this cycle and the shared prospective-cycle family."""

    with family_process_lock():
        with _local_process_lock():
            yield


def _safe_error(exc: BaseException) -> str:
    """Keep provider credentials out of logs if a dependency echoes them."""

    message = str(exc) or type(exc).__name__
    key = os.environ.get("OHLC_API_KEY", "")
    if key:
        message = message.replace(key, "[REDACTED]")
    return message[:500]


def _retry_count() -> int:
    try:
        return max(1, min(int(os.environ.get("QUANTLAB_PROVIDER_RETRIES", "3")), 5))
    except ValueError:
        return 3


def _retry_delay() -> float:
    try:
        return max(0.0, min(float(os.environ.get("QUANTLAB_PROVIDER_RETRY_DELAY_SECONDS", "2")), 60.0))
    except ValueError:
        return 2.0


def _download_with_retry(symbol: str, key: str, start: date, end: date, as_of: date) -> list[dict[str, object]]:
    attempts = _retry_count()
    delay = _retry_delay()
    for attempt in range(1, attempts + 1):
        try:
            return download_raw_bars(symbol, key, start, end, as_of)
        except RuntimeError:
            if attempt == attempts:
                raise
            if delay:
                sleep(delay * attempt)
    return []


def _latest_confirmed_date(now_local, dataset_last: date) -> date:
    """Do not treat an in-progress current session as a final EOD close."""

    today = now_local.date()
    if is_nyse_session(today) and now_local.time() >= time(17, 0):
        return today
    previous = today - timedelta(days=1)
    while not is_nyse_session(previous):
        previous -= timedelta(days=1)
    return previous


def probe_provider(dataset_last: date, now_local) -> dict[str, object]:
    key = require_config("OHLC_API_KEY")
    today = now_local.date()
    start = min(dataset_last, today)
    bars: dict[str, list[dict[str, object]]] = {}
    for symbol in ("AAPL", "MSFT", "NVDA"):
        bars[symbol] = download_raw_bars(symbol, key, start, today, today)
    dates = {str(row["date"]) for rows in bars.values() for row in rows}
    candidate = max((date.fromisoformat(value) for value in dates), default=None)
    confirmed_limit = _latest_confirmed_date(now_local, dataset_last)
    if candidate and candidate > confirmed_limit:
        candidate = confirmed_limit
    return {
        "queried_from": start.isoformat(),
        "queried_to": today.isoformat(),
        "dates_by_symbol": {symbol: sorted({str(row["date"]) for row in rows}) for symbol, rows in bars.items()},
        "provider_latest_date": candidate.isoformat() if candidate else None,
        "confirmed_limit": confirmed_limit.isoformat(),
        "new_session_available": bool(candidate and candidate > dataset_last),
    }


def refresh_versioned_dataset(probe: dict[str, object], current: date, env: dict[str, str]) -> None:
    if not probe["new_session_available"]:
        return
    end = str(probe["provider_latest_date"])
    child_env = dict(env)
    child_env["QUANTLAB_HISTORY_END"] = end
    child_env["QUANTLAB_HISTORY_AS_OF"] = current.isoformat()
    completed = subprocess.run(
        [sys.executable, str(IMPORTER)],
        cwd=str(ROOT),
        env=child_env,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "fallo sin detalle").strip()
        raise RuntimeError(f"No se pudo crear el paquete histórico versionado: {detail}")


def probe_provider_complete(dataset_last: date, now_local) -> dict[str, object]:
    """Require one common, confirmed EOD date for every tracked asset."""

    key = require_config("OHLC_API_KEY")
    today = now_local.date()
    start = min(dataset_last, today)
    bars = {
        symbol: _download_with_retry(symbol, key, start, today, today)
        for symbol in SYMBOLS
    }
    dates_by_symbol = {
        symbol: sorted({str(row["date"]) for row in rows if row.get("date")})
        for symbol, rows in bars.items()
    }
    date_sets = [set(values) for values in dates_by_symbol.values()]
    common_dates = set.intersection(*date_sets) if date_sets else set()
    candidate = max((date.fromisoformat(value) for value in common_dates), default=None)
    confirmed_limit = _latest_confirmed_date(now_local, dataset_last)
    if candidate and candidate > confirmed_limit:
        candidate = confirmed_limit
    complete = candidate is not None and all(dates_by_symbol[symbol] for symbol in SYMBOLS)
    provider_ready = bool(complete and candidate and candidate >= confirmed_limit and candidate >= dataset_last)
    reason = None
    if not complete:
        reason = "OHLC no entregó una fecha EOD común y completa para los tres activos."
    elif candidate and candidate < confirmed_limit:
        reason = "La cotización común del proveedor está desactualizada respecto al dataset local."
    return {
        "queried_from": start.isoformat(),
        "queried_to": today.isoformat(),
        "dates_by_symbol": dates_by_symbol,
        "provider_latest_date": candidate.isoformat() if candidate else None,
        "confirmed_limit": confirmed_limit.isoformat(),
        "provider_ready": provider_ready,
        "new_session_available": bool(candidate and candidate > dataset_last),
        "quotes_updated": bool(candidate and candidate > dataset_last),
        "missing_symbols": [symbol for symbol in SYMBOLS if not dates_by_symbol[symbol]],
        "reason": reason,
    }


def _empty_evaluation() -> dict[str, list[dict[str, object]]]:
    return {"evaluated": [], "waiting": []}


def _legacy_main() -> None:
    load_backend_env()
    logging.basicConfig(filename=LOG_PATH, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    now_local = current_new_york_datetime()
    with process_lock():
        before = load_temporal_dataset()
        provider = probe_provider(date.fromisoformat(str(before.rows[-1]["date"])), now_local)
        refresh_versioned_dataset(provider, now_local.date(), dict(os.environ))
        dataset = load_temporal_dataset()
        evaluation = evaluate_pending_forecasts(dataset)
        generated: list[dict[str, object]] = []
        operational_models, skipped = _operational_models()
        for model in operational_models:
            compatibility = _model_compatibility(model, dataset)
            if not compatibility.get("compatible"):
                skipped.append({"symbol": str(model.get("symbol", "")), "reason": str(compatibility.get("reason", "modelo no compatible; no se reentrena automáticamente"))})
                continue
            try:
                forecast = agent_forecast(AgentForecastRequest(model_id=str(model["model_id"])))
                generated.append({
                    "forecast_id": forecast["forecast_id"],
                    "symbol": forecast["symbol"],
                    "target_date": forecast["target_date"],
                    "status": forecast["status"],
                    "persisted_new": bool(forecast.get("persisted_new", True)),
                    "idempotent_recovered": bool(forecast.get("idempotent_recovered", False)),
                })
            except Exception as exc:  # surfaced in safe summary and log, never a secret
                skipped.append({"symbol": str(model.get("symbol", "")), "reason": str(exc)})
        result = {
            "utc_completed_at": current_new_york_datetime().astimezone(timezone.utc).isoformat(),
            "provider": provider,
            "dataset_id": dataset.metadata.get("dataset_id"),
            "dataset_sha256": dataset.metadata.get("sha256"),
            "evaluated": len(evaluation["evaluated"]),
            "waiting": len(evaluation["waiting"]),
            "generated": generated,
            "generated_new": sum(1 for item in generated if item.get("persisted_new")),
            "generated_idempotent_recovered": sum(1 for item in generated if item.get("idempotent_recovered")),
            "skipped": skipped,
            "metrics": forecast_metrics(),
        }
        logging.info("prospective cycle completed: %s", json.dumps(result, ensure_ascii=False, default=str))
        print(json.dumps(result, ensure_ascii=False, default=str))


def main() -> dict[str, object]:
    """Execute and persist one observable cycle with safe terminal output."""

    load_backend_env()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=LOG_PATH, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cycle_id = str(uuid4())
    started_at = datetime.now(timezone.utc)
    started_perf = perf_counter()
    result: dict[str, object] = {
        "cycle_id": cycle_id,
        "started_at_utc": started_at.isoformat(),
        "status": "running",
        "provider": {},
        "errors": [],
        "generated": [],
        "skipped": [],
        "evaluated": 0,
        "waiting": 0,
    }
    try:
        with process_lock():
            now_local = current_new_york_datetime()
            before = load_temporal_dataset()
            dataset_last = date.fromisoformat(str(before.rows[-1]["date"]))
            result["latest_session"] = dataset_last.isoformat()
            if not is_nyse_session(now_local.date()):
                result["status"] = "waiting_for_market"
                result["errors"] = ["No hay sesión NYSE en la fecha local; no se generaron pronósticos."]
            else:
                provider = probe_provider_complete(dataset_last, now_local)
                result["provider"] = provider
                result["provider_latest_date"] = provider.get("provider_latest_date")
                if not provider["provider_ready"]:
                    result["status"] = "waiting_for_data"
                    if provider.get("reason"):
                        result["errors"] = [str(provider["reason"])]
                else:
                    refresh_versioned_dataset(provider, now_local.date(), dict(os.environ))
                    dataset = load_temporal_dataset()
                    evaluation = evaluate_pending_forecasts(dataset)
                    result["evaluated"] = len(evaluation["evaluated"])
                    result["waiting"] = len(evaluation["waiting"])
                    generated: list[dict[str, object]] = []
                    operational_models, skipped = _operational_models()
                    errors: list[str] = []
                    for model in operational_models:
                        compatibility = _model_compatibility(model, dataset)
                        if not compatibility.get("compatible"):
                            skipped.append({
                                "symbol": str(model.get("symbol", "")),
                                "reason": str(compatibility.get("reason", "modelo no compatible; no se reentrena automáticamente")),
                            })
                            continue
                        try:
                            forecast = agent_forecast(AgentForecastRequest(model_id=str(model["model_id"])))
                            generated.append({
                                "forecast_id": forecast["forecast_id"],
                                "symbol": forecast["symbol"],
                                "target_date": forecast["target_date"],
                                "status": forecast["status"],
                                "persisted_new": bool(forecast.get("persisted_new", True)),
                                "idempotent_recovered": bool(forecast.get("idempotent_recovered", False)),
                            })
                        except Exception as exc:
                            safe_error = _safe_error(exc)
                            errors.append(safe_error)
                            skipped.append({"symbol": str(model.get("symbol", "")), "reason": safe_error})
                    result["generated"] = generated
                    result["generated_new"] = sum(1 for item in generated if item.get("persisted_new"))
                    result["generated_idempotent_recovered"] = sum(1 for item in generated if item.get("idempotent_recovered"))
                    result["skipped"] = skipped
                    result["errors"] = errors
                    result["latest_session"] = str(dataset.rows[-1]["date"])
                    result["dataset_id"] = dataset.metadata.get("dataset_id")
                    result["dataset_sha256"] = dataset.metadata.get("sha256")
                    result["status"] = "completed"
    except RuntimeError as exc:
        safe_error = _safe_error(exc)
        result["status"] = "already_running" if "otra ejecución" in safe_error.lower() else "retryable_failure"
        result["errors"] = [safe_error]
        if "otra ejecuci" in safe_error.lower():
            result["status"] = "already_running"
    except (OSError, ValueError) as exc:
        result["status"] = "retryable_failure"
        result["errors"] = [_safe_error(exc)]
    finally:
        result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        result["duration_ms"] = round((perf_counter() - started_perf) * 1000, 3)
        result["metrics"] = forecast_metrics()
        try:
            save_cycle(result)
        except Exception as exc:
            logging.error("No se pudo persistir el resumen del ciclo %s: %s", cycle_id, _safe_error(exc))
        logging.info("prospective cycle: %s", json.dumps(result, ensure_ascii=False, default=str))
    print(json.dumps(result, ensure_ascii=False, default=str))
    return result


if __name__ == "__main__":
    try:
        outcome = main()
    except (OSError, RuntimeError, ValueError) as exc:
        logging.basicConfig(filename=LOG_PATH, level=logging.ERROR)
        logging.error("prospective cycle failed: %s", exc)
        print(f"No se pudo completar el ciclo prospectivo: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if outcome.get("status") == "retryable_failure":
        raise SystemExit(1)
