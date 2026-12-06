"""Autonomous, paper-only orchestration for the three virtual portfolios.

The existing prospective cycles remain the source of market data and agent
decisions.  This module only coordinates them with the independent virtual
portfolio ledger.  It never connects to a broker, never retrains a model and
never turns a historical decision into an order after manual activation.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timezone
import json
import os
from pathlib import Path
import re
from time import perf_counter
from typing import Any, Iterator, Mapping
from uuid import uuid4

try:  # pragma: no cover - platform branch
    import msvcrt
except ImportError:  # pragma: no cover - exercised on non-Windows development hosts
    msvcrt = None

from config import load_backend_env
from market_calendar import is_nyse_session
from prospective_family_lock import process_lock as family_process_lock
from prospective import current_new_york_datetime
from task_execution import execution_status
from temporal_data import load_temporal_dataset
from windows_scheduler import query_task
from virtual_portfolio_store import (
    automation_cycle_stats,
    list_automation_cycles,
    list_portfolios,
    save_automation_cycle,
    stats,
)
from virtual_portfolios import (
    autonomous_decision_candidates,
    canonical_model_audit,
    evaluate_position_risk_exits,
    get_portfolio_details,
    initialize_portfolios,
    queue_decisions,
    settle_portfolio,
)


ROOT = Path(__file__).resolve().parent
LOCK_PATH = ROOT / "data" / "virtual-portfolio-cycle.lock"
TASK_NAME = "QuantLabAI-VirtualPortfolioCycle"
AUTOMATION_MARKER = ROOT / "data" / "virtual-portfolio-automation-task.json"


def _safe_error(exc: BaseException) -> str:
    message = str(exc) or type(exc).__name__
    for name, value in os.environ.items():
        if value and any(token in name.upper() for token in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
            message = message.replace(value, "[REDACTED]")
    return re.sub(r"(?i)(api[_-]?key|token|secret|password)=([^\s&;]+)", r"\1=[REDACTED]", message)[:500]


@contextmanager
def process_lock() -> Iterator[None]:
    """Prevent two virtual cycles from settling the same ledger concurrently."""

    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    if msvcrt is None:  # pragma: no cover - the implementation is covered through the public cycle
        try:
            handle = LOCK_PATH.open("x", encoding="ascii")
        except FileExistsError as exc:
            raise RuntimeError("Ya existe otra ejecución del ciclo de carteras virtuales.") from exc
        try:
            handle.write(str(os.getpid()))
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
        raise RuntimeError("Ya existe otra ejecución del ciclo de carteras virtuales.") from exc
    try:
        yield
    finally:
        try:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        finally:
            handle.close()


def _cycle_ready(value: Mapping[str, Any]) -> bool:
    status = str(value.get("status", ""))
    if status not in {"completed", "completed_with_news_errors"}:
        return False
    provider = value.get("provider") or {}
    return bool(provider.get("provider_ready", True))

def _source_cycle_summary(ml_cycle: Mapping[str, Any], multiagent_cycle: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "quantitative": {
            "cycle_id": ml_cycle.get("cycle_id"),
            "status": ml_cycle.get("status"),
            "latest_session": ml_cycle.get("latest_session"),
            "provider_latest_date": ml_cycle.get("provider_latest_date"),
            "generated_count": len(ml_cycle.get("generated") or []),
            "evaluated_count": ml_cycle.get("evaluated", 0),
            "errors": ml_cycle.get("errors", []),
        },
        "multiagent": {
            "cycle_id": multiagent_cycle.get("cycle_id"),
            "status": multiagent_cycle.get("status"),
            "latest_session": multiagent_cycle.get("latest_session"),
            "target_session": multiagent_cycle.get("target_session"),
            "decision_count": len((multiagent_cycle.get("result") or {}).get("decision_ids", [])),
            "errors": multiagent_cycle.get("errors", []),
        },
    }


def _run_source_cycles() -> tuple[dict[str, Any], dict[str, Any]]:
    """Reuse the already existing ML and multiagent prospective cycles."""

    from scripts.run_prospective_cycle import main as run_quantitative_cycle
    from multiagent_prospective import run_multiagent_prospective_cycle

    return run_quantitative_cycle(), run_multiagent_prospective_cycle()


def _portfolio_state(portfolio_id: str, latest_session: str, cutoff: datetime, model_audit: dict[str, Any], *, data_ready: bool, mode: str) -> dict[str, Any]:
    portfolio = next((item for item in list_portfolios() if item.get("portfolio_id") == portfolio_id), None)
    if portfolio is None:
        return {"status": "missing", "errors": ["Cartera no inicializada."]}
    status = str(portfolio.get("status"))
    result: dict[str, Any] = {
        "status": status,
        "decision_ids": [],
        "orders_created": 0,
        "orders_filled": 0,
        "orders_skipped": 0,
        "would_queue": 0,
        "would_settle": 0,
        "blocked": [],
        "errors": [],
    }
    if status != "ACTIVE":
        result["reason"] = "inactive_or_paused"
        return result
    if not data_ready:
        result["reason"] = "provider_or_temporal_data_not_ready"
        result["blocked"].append({"reason": "provider_or_temporal_data_not_ready"})
        return result
    try:
        before = get_portfolio_details(portfolio_id, mark=False)
        if mode == "DRY_RUN":
            candidates = autonomous_decision_candidates(
                portfolio_id,
                latest_session=latest_session,
                cutoff_utc=cutoff,
                audit=model_audit,
            )
            risk_exits = evaluate_position_risk_exits(portfolio_id, latest_session=latest_session, dry_run=True)
            result["blocked"] = candidates["blocked"]
            result["would_queue"] = len(candidates["eligible"]) + len(risk_exits.get("triggered", []))
            result["risk_exit_triggers"] = risk_exits.get("triggered", [])
            result["metrics"] = before.get("metrics", {})
            result["latest_session"] = before.get("latest_session")
            result["reason"] = "dry_run_no_ledger_mutation"
            return result
        before_orders = {str(item.get("order_id")): str(item.get("status")) for item in before.get("orders", [])}
        settled = settle_portfolio(portfolio_id)
        result["orders_filled"] += sum(
            1 for item in settled.get("orders", [])
            if before_orders.get(str(item.get("order_id"))) != "filled" and item.get("status") == "filled"
        )
        candidates = autonomous_decision_candidates(
            portfolio_id,
            latest_session=latest_session,
            cutoff_utc=cutoff,
            audit=model_audit,
        )
        result["blocked"] = candidates["blocked"]
        ids = [str(item["decision_id"]) for item in candidates["eligible"]]
        if ids:
            queued = queue_decisions(portfolio_id, ids)
            result["decision_ids"] = ids
            result["orders_created"] = len(queued.get("orders", []))
            result["orders_skipped"] = sum(1 for item in queued.get("orders", []) if item.get("status") == "skipped")
        risk_exits = evaluate_position_risk_exits(portfolio_id, latest_session=latest_session, dry_run=False)
        if risk_exits.get("orders"):
            result["orders_created"] += len(risk_exits["orders"])
            result["risk_exit_orders"] = [item["order_id"] for item in risk_exits["orders"]]
        # A second settlement is intentionally safe: newly enqueued targets
        # are future sessions, while any already-confirmed pending order is
        # handled exactly once by the ledger's unique order/operation keys.
        settled = settle_portfolio(portfolio_id)
        result["orders_filled"] += sum(1 for item in settled.get("orders", []) if item.get("status") == "filled") - result["orders_filled"]
        result["metrics"] = settled.get("metrics", {})
        result["latest_session"] = settled.get("latest_session")
    except (OSError, RuntimeError, ValueError) as exc:
        result["errors"].append(_safe_error(exc))
        result["reason"] = "portfolio_cycle_error"
    return result


def run_virtual_portfolio_cycle(*, run_upstream_cycles: bool = True, mode: str = "DRY_RUN") -> dict[str, Any]:
    """Run one autonomous virtual cycle and persist an auditable summary."""

    load_backend_env()
    mode = str(mode).upper()
    if mode not in {"DRY_RUN", "PAPER_ONLY"}:
        raise ValueError("Modo de ciclo no permitido; use DRY_RUN o PAPER_ONLY.")
    cycle_id = str(uuid4())
    started = datetime.now(timezone.utc)
    timer = perf_counter()
    result: dict[str, Any] = {
        "cycle_id": cycle_id,
        "mode": mode,
        "started_at_utc": started.isoformat(),
        "status": "running",
        "provider": {},
        "portfolios": {},
        "errors": [],
        "result": {"orders_created": 0, "orders_filled": 0, "orders_skipped": 0, "blocked": 0},
    }
    try:
        with process_lock():
            existing = list_portfolios()
            if not existing:
                initialize_portfolios()
            now_local = current_new_york_datetime()
            dataset = load_temporal_dataset()
            latest_session = str(dataset.rows[-1]["date"])
            result["latest_session"] = latest_session
            if not is_nyse_session(now_local.date()):
                result["status"] = "waiting_for_market"
                result["errors"] = ["No hay sesión NYSE en la fecha local; no se generaron órdenes virtuales."]
            else:
                if run_upstream_cycles:
                    ml_cycle, multiagent_cycle = _run_source_cycles()
                else:
                    ml_cycle, multiagent_cycle = ({"status": "completed", "provider": {"provider_ready": True}}, {"status": "completed", "provider": {"provider_ready": True}})
                result["provider"] = _source_cycle_summary(ml_cycle, multiagent_cycle)
                data_ready = _cycle_ready(ml_cycle) and _cycle_ready(multiagent_cycle)
                dataset = load_temporal_dataset()
                latest_session = str(dataset.rows[-1]["date"])
                result["latest_session"] = latest_session
                if bool(dataset.metadata.get("stale")):
                    data_ready = False
                    result["errors"].append("El dataset local está desactualizado; se bloqueó la autonomía virtual.")
                if not data_ready:
                    result["status"] = "blocked"
                    result["errors"].append("El proveedor no confirmó un snapshot EOD común y válido.")
                else:
                    model_audit = canonical_model_audit()
                    result["model_audit"] = model_audit
                    context = None
                    try:
                        from prospective import prospective_context
                        context = prospective_context(dataset)
                        result["target_session"] = context.target_date.isoformat()
                    except (OSError, ValueError, RuntimeError) as exc:
                        result["errors"].append(_safe_error(exc))
                    cutoff = datetime.now(timezone.utc)
                    with family_process_lock():
                        for portfolio in list_portfolios():
                            portfolio_id = str(portfolio["portfolio_id"])
                            state = _portfolio_state(
                                portfolio_id,
                                latest_session,
                                cutoff,
                                model_audit,
                                data_ready=bool(context),
                                mode=mode,
                            )
                            result["portfolios"][portfolio_id] = state
                            for error in state.get("errors", []):
                                result["errors"].append(f"{portfolio_id}: {error}")
                            result["result"]["orders_created"] += int(state.get("orders_created", 0))
                            result["result"]["orders_filled"] += int(state.get("orders_filled", 0))
                            result["result"]["orders_skipped"] += int(state.get("orders_skipped", 0))
                            result["result"]["blocked"] += len(state.get("blocked", []))
                    if result["errors"]:
                        result["status"] = "completed_with_blocks"
                    elif int(result["result"].get("blocked", 0)):
                        result["status"] = "completed_with_blocks"
                    else:
                        result["status"] = "completed"
    except RuntimeError as exc:
        result["status"] = "already_running" if "otra ejecución" in str(exc).lower() else "retryable_failure"
        result["errors"] = [_safe_error(exc)]
    except (OSError, ValueError) as exc:
        result["status"] = "retryable_failure"
        result["errors"] = [_safe_error(exc)]
    finally:
        result["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        result["duration_seconds"] = round(perf_counter() - timer, 6)
        try:
            save_automation_cycle(result)
        except (OSError, RuntimeError, ValueError) as exc:
            result["errors"].append(_safe_error(exc))
    return result


def _load_marker(path: Path | None = None) -> dict[str, Any] | None:
    try:
        payload = json.loads((path or AUTOMATION_MARKER).read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def automation_status(*, limit: int = 10) -> dict[str, Any]:
    """Return safe status for the virtual portfolio automation panel."""

    marker = _load_marker()
    task_name = str(marker.get("task_name") or TASK_NAME) if marker else TASK_NAME
    scheduler = query_task(task_name)
    verification = str(scheduler.get("verification") or "unverifiable")
    registered = verification == "registered"
    enabled = scheduler.get("enabled")
    state = str(scheduler.get("state") or "").lower()
    if registered and state == "running":
        scheduler_status = "running"
    elif registered and enabled is False:
        scheduler_status = "disabled"
    elif registered:
        scheduler_status = "registered"
    elif verification == "absent":
        scheduler_status = "absent"
    else:
        scheduler_status = "unverifiable"
    portfolios = list_portfolios()
    cycles = list_automation_cycles(limit=limit)
    latest = cycles[0] if cycles else None
    active = [item for item in portfolios if item.get("status") == "ACTIVE"]
    recent_blockers: list[dict[str, Any]] = []
    for cycle in cycles:
        for portfolio_id, state in (cycle.get("portfolios") or {}).items():
            for blocker in state.get("blocked", []) if isinstance(state, dict) else []:
                recent_blockers.append({"cycle_id": cycle.get("cycle_id"), "portfolio_id": portfolio_id, **dict(blocker)})
    recent_blockers = recent_blockers[:20]
    return {
        "mode": "PAPER_ONLY",
        "configured": registered,
        "status": scheduler_status,
        "task_name": task_name,
        "task": {
            "verification": verification,
            "exists": scheduler.get("exists"),
            "enabled": enabled,
            "state": scheduler.get("state"),
            "last_run_time": scheduler.get("last_run_time"),
            "next_run_time": scheduler.get("next_run_time"),
            "last_task_result": scheduler.get("last_task_result"),
            "runtime_state_verifiable": scheduler.get("runtime_state_verifiable", scheduler.get("source") != "task_file_xml"),
            "source": scheduler.get("source"),
            **({"error": scheduler["error"]} if scheduler.get("error") else {}),
        },
        "schedule": ({"time": marker.get("schedule_time"), "timezone": marker.get("timezone", "America/New_York"), "frequency": "daily", "next_run_time": scheduler.get("next_run_time"), "verified": registered} if marker or scheduler.get("next_run_time") else None),
        "virtual_autonomy_active": bool(registered and active),
        "active_portfolios": [str(item["portfolio_id"]) for item in active],
        "last_cycle": latest,
        "last_market_update": latest.get("latest_session") if latest else None,
        "next_target_session": latest.get("target_session") if latest else None,
        "pending_orders": stats().get("pending_orders", 0),
        "evaluated_orders": stats().get("filled_operations", 0),
        "recent_errors": [item for item in cycles if item.get("errors")][:5],
        "execution_observability": execution_status(task_name=task_name),
        "recent_blockers": recent_blockers,
        "cycle_stats": automation_cycle_stats(),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "message": "La autonomía virtual está activa para carteras ACTIVE y una tarea verificada." if registered and active else "No se pudo verificar la tarea; esto no demuestra que esté ausente." if scheduler_status == "unverifiable" else "La tarea de carteras virtuales no está configurada; una cartera ACTIVE por sí sola no activa la autonomía programada.",
        "limitations": [
            "Capital exclusivamente virtual; no hay broker ni ejecución real.",
            "Las liquidaciones usan cierres EOD diferidos y no representan fills bursátiles reales.",
            "El dataset raw local no demuestra integridad point-in-time completa.",
            "No hay reentrenamiento automático ni promoción de modelos.",
        ],
    }


def list_cycles(*, limit: int = 20) -> list[dict[str, Any]]:
    return list_automation_cycles(limit=limit)
