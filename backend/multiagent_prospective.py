"""Ciclo prospectivo independiente para la coordinación de tres agentes.

Este módulo no modifica ``run_prospective_cycle.py`` ni el registro del primer
agente. Consulta el mismo adaptador de OHLC.io, actualiza el observatorio de
noticias y persiste únicamente decisiones PAPER_COORDINATION en su almacén
append-only.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timezone
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Any, Iterator, Sequence
from uuid import uuid4

try:  # pragma: no cover - la rama depende de la plataforma de ejecución
    import msvcrt
except ImportError:  # pragma: no cover
    msvcrt = None

from config import load_backend_env
from multiagent_coordinator import COORDINATION_POLICY_VERSION, PARTIAL_CONTEXT_POLICY_VERSION
from multiagent_coordinator_service import run_for_symbols
from multiagent_coordinator_store import list_cycles, save_cycle
from news_service import ingest_news
from prospective import current_new_york_datetime, prospective_context
from temporal_data import load_temporal_dataset
from prospective_family_lock import process_lock as family_process_lock


ROOT = Path(__file__).resolve().parent
LOCK_PATH = ROOT / "data" / "multiagent-prospective-cycle.lock"
SYMBOLS = ("AAPL", "MSFT", "NVDA")
DEFAULT_POLICIES = (COORDINATION_POLICY_VERSION, PARTIAL_CONTEXT_POLICY_VERSION)


def _safe_error(exc: BaseException) -> str:
    message = str(exc) or type(exc).__name__
    for name, value in os.environ.items():
        if value and any(token in name.upper() for token in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            message = message.replace(value, "[REDACTED]")
    message = re.sub(r"(?i)(api[_-]?key|token|secret|password)=([^\s&;]+)", r"\1=[REDACTED]", message)
    return message[:500]


@contextmanager
def _local_process_lock() -> Iterator[None]:
    """Prevent duplicate executions without requiring a service or open port."""

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if msvcrt is None:  # pragma: no cover - fallback for development platforms
        try:
            handle = LOCK_PATH.open("x", encoding="ascii")
        except FileExistsError as exc:
            raise RuntimeError("Ya existe otra ejecución del ciclo multiagente.") from exc
        try:
            handle.write("0")
            handle.flush()
            yield
        finally:
            handle.close()
            try:
                LOCK_PATH.unlink()
            except FileNotFoundError:
                pass
        return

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
        raise RuntimeError("Ya existe otra ejecución del ciclo multiagente.") from exc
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


def _provider_helpers():
    """Load the existing provider probe/importer lazily to avoid an import cycle."""

    from scripts.run_prospective_cycle import probe_provider_complete, refresh_versioned_dataset

    return probe_provider_complete, refresh_versioned_dataset


def _news_summary(value: dict[str, Any]) -> dict[str, Any]:
    return {
        "observed_at_utc": value.get("observed_at_utc"),
        "inserted": value.get("inserted", 0),
        "duplicates": value.get("duplicates", 0),
        "skipped": value.get("skipped", 0),
        "source_results": value.get("source_results", []),
        "errors": value.get("errors", []),
        "stats": value.get("stats", {}),
        "limitations": value.get("limitations", []),
    }


def _policy_summary(value: dict[str, Any]) -> dict[str, Any]:
    decisions = value.get("decisions", [])
    counts = Counter(str(item.get("final_decision", "NO_DECISION")) for item in decisions)
    availability = {
        name: {"available": 0, "missing": 0}
        for name in ("quantitative", "news", "market")
    }
    for item in decisions:
        coordination = item.get("coordination", {})
        evidence = set(coordination.get("evidence_agents", []))
        missing = set(coordination.get("missing_agents", []))
        for name in availability:
            if name in evidence:
                availability[name]["available"] += 1
            elif name in missing:
                availability[name]["missing"] += 1
    pending = sum(1 for item in decisions if item.get("status") == "pending")
    abstentions = sum(1 for item in decisions if item.get("decision_type") == "ABSTAIN")
    blockers = [
        {
            "symbol": item.get("symbol"),
            "reason": item.get("coordination", {}).get("abstention_reason"),
            "missing_agents": item.get("coordination", {}).get("missing_agents", []),
        }
        for item in decisions
        if item.get("coordination", {}).get("abstention_reason")
    ]
    return {
        "decision_ids": [item.get("decision_id") for item in decisions],
        "errors": value.get("errors", []),
        "frequencies": dict(sorted(counts.items())),
        "agent_availability": availability,
        "abstentions": abstentions,
        "pending": pending,
        "evaluated": sum(1 for item in decisions if item.get("status") == "evaluated"),
        "blockers": blockers,
    }


def _empty_result(cycle_id: str, started: datetime) -> dict[str, Any]:
    return {
        "cycle_id": cycle_id,
        "started_at_utc": started.isoformat(),
        "status": "running",
        "provider": {},
        "news": {},
        "policies": {},
        "errors": [],
        "result": {"decision_ids": [], "symbols": list(SYMBOLS)},
    }


def run_multiagent_prospective_cycle(
    *,
    policies: Sequence[str] = DEFAULT_POLICIES,
    limit_per_source: int = 20,
    news_max_age_hours: int = 48,
) -> dict[str, Any]:
    """Run one idempotent, virtual-only cycle and return a safe summary."""

    load_backend_env()
    selected = tuple(dict.fromkeys(str(item) for item in policies))
    unsupported = [item for item in selected if item not in DEFAULT_POLICIES]
    if not selected or unsupported:
        raise ValueError("La lista de políticas debe contener solo políticas soportadas y no estar vacía.")
    if not 1 <= int(limit_per_source) <= 100:
        raise ValueError("limit_per_source debe estar entre 1 y 100.")
    if not 1 <= int(news_max_age_hours) <= 7200:
        raise ValueError("news_max_age_hours debe estar entre 1 y 7200.")

    cycle_id = str(uuid4())
    started = datetime.now(timezone.utc)
    timer = perf_counter()
    result = _empty_result(cycle_id, started)

    try:
        with process_lock():
            now_local = current_new_york_datetime()
            before = load_temporal_dataset()
            latest = date.fromisoformat(str(before.rows[-1]["date"]))
            result["latest_session"] = latest.isoformat()
            if now_local.date().weekday() >= 5:
                result["status"] = "waiting_for_market"
                result["errors"] = ["No hay sesión NYSE en la fecha local; no se generaron decisiones."]
            else:
                probe_provider_complete, refresh_versioned_dataset = _provider_helpers()
                provider = probe_provider_complete(latest, now_local)
                result["provider"] = provider
                if not provider.get("provider_ready"):
                    result["status"] = "waiting_for_data"
                    if provider.get("reason"):
                        result["errors"] = [str(provider["reason"])]
                else:
                    refresh_versioned_dataset(provider, now_local.date(), dict(os.environ))
                    dataset = load_temporal_dataset()
                    result["latest_session"] = str(dataset.rows[-1]["date"])
                    context = prospective_context(dataset)

                    # La observación ocurre después de confirmar el cierre y
                    # antes de construir los informes, conservando UTC.
                    news = ingest_news(limit_per_source=int(limit_per_source))
                    result["news"] = _news_summary(news)
                    cutoff = datetime.now(timezone.utc).isoformat()
                    result["target_session"] = context.target_date.isoformat()
                    for policy in selected:
                        outcome = run_for_symbols(
                            observation_date=context.observation_date,
                            target_session=context.target_date,
                            cutoff_utc=cutoff,
                            news_max_age_hours=int(news_max_age_hours),
                            policy_version=policy,
                        )
                        result["policies"][policy] = _policy_summary(outcome)
                    all_ids = [
                        item
                        for summary in result["policies"].values()
                        for item in summary.get("decision_ids", [])
                    ]
                    result["result"] = {
                        "decision_ids": all_ids,
                        "symbols": list(SYMBOLS),
                        "pending": sum(summary.get("pending", 0) for summary in result["policies"].values()),
                        "evaluated": sum(summary.get("evaluated", 0) for summary in result["policies"].values()),
                    }
                    result["status"] = "completed" if not news.get("errors") else "completed_with_news_errors"
    except RuntimeError as exc:
        result["status"] = "skipped_locked" if "otra ejecución" in str(exc).lower() else "provider_error"
        result["errors"] = [_safe_error(exc)]
    except (OSError, ValueError) as exc:
        result["status"] = "error"
        result["errors"] = [_safe_error(exc)]
    finally:
        completed = datetime.now(timezone.utc)
        result["completed_at_utc"] = completed.isoformat()
        result["duration_seconds"] = round(perf_counter() - timer, 6)

    saved, _ = save_cycle(result)
    return saved


def prospective_cycle_status(*, limit: int = 10) -> dict[str, Any]:
    from multiagent_coordinator_store import cycle_stats

    return {"cycles": list_cycles(limit=limit), "stats": cycle_stats(), "configured": False}

