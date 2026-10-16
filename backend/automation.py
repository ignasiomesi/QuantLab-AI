"""Read-only status for the optional Windows Task Scheduler integration.

The scheduler is deliberately configured outside FastAPI. This module only
reads non-secret installer metadata, queries Windows read-only (including the
registered task definition when runtime info is permission-restricted), and
combines it with the append-only cycle registry. It never creates a task,
opens a port, or reads an API key.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

from ml_evaluation_store import forecast_metrics, latest_cycle, list_cycles
from task_execution import execution_status
from windows_scheduler import query_task


BACKEND_ROOT = Path(__file__).resolve().parent
AUTOMATION_MARKER = BACKEND_ROOT / "data" / "automation-task.json"
TASK_NAME = "QuantLabAI-ProspectiveCycle"


def _load_marker(path: Path | None = None) -> dict[str, Any] | None:
    path = path or AUTOMATION_MARKER
    try:
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, OSError, ValueError, TypeError):
        return None
    return payload if isinstance(payload, dict) else None


def _task_is_registered(task_name: str) -> bool:
    """Compatibility helper used by older callers; status is richer below."""

    return query_task(task_name).get("verification") == "registered"


def _recent_errors(limit: int = 5) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for cycle in list_cycles(50):
        if cycle.get("status") not in {"completed", "waiting_for_data", "waiting_for_market"} or (
            cycle.get("errors") and cycle.get("status") != "waiting_for_market"
        ):
            result.append(
                {
                    "cycle_id": cycle.get("cycle_id"),
                    "completed_at_utc": cycle.get("completed_at_utc"),
                    "status": cycle.get("status"),
                    "errors": cycle.get("errors", []),
                }
            )
        if len(result) >= limit:
            break
    return result


def automation_status() -> dict[str, Any]:
    """Return safe, local automation state for the Agents panel."""

    marker = _load_marker()
    task_name = str(marker.get("task_name") or TASK_NAME) if marker else TASK_NAME
    scheduler = query_task(task_name)
    verification = str(scheduler.get("verification") or "unverifiable")
    registered = verification == "registered"
    enabled = scheduler.get("enabled")
    state = str(scheduler.get("state") or "").lower()
    if registered and state == "running":
        status = "running"
    elif registered and enabled is False:
        status = "disabled"
    elif registered:
        status = "registered"
    elif verification == "absent":
        status = "absent"
    else:
        status = "unverifiable"
    cycle = latest_cycle()
    metrics = forecast_metrics()
    schedule = {
        "time": marker.get("schedule_time") if marker else None,
        "timezone": marker.get("timezone", "America/New_York") if marker else "America/New_York",
        "frequency": marker.get("frequency", "daily") if marker else "daily",
        "next_run_time": scheduler.get("next_run_time"),
        "verified": registered and scheduler.get("next_run_time") is not None,
        "source": "windows_scheduler" if registered else ("marker" if marker else None),
    }
    if not marker and not scheduler.get("next_run_time"):
        schedule = None
    task = {
        "verification": verification,
        "exists": scheduler.get("exists"),
        "enabled": enabled,
        "state": scheduler.get("state"),
        "last_run_time": scheduler.get("last_run_time"),
        "next_run_time": scheduler.get("next_run_time"),
        "last_task_result": scheduler.get("last_task_result"),
        "runtime_state_verifiable": scheduler.get("runtime_state_verifiable", scheduler.get("source") != "task_file_xml"),
        "source": scheduler.get("source"),
    }
    if scheduler.get("error"):
        task["error"] = scheduler["error"]
    if status in {"registered", "running"}:
        message = "La tarea de Windows está registrada y fue verificada localmente."
    elif status == "disabled":
        message = "La tarea está registrada pero deshabilitada."
    elif status == "absent":
        message = "Windows confirmó que la tarea no está registrada."
    else:
        message = "No se pudo verificar el Programador de tareas; esto no demuestra que la tarea esté ausente."
    return {
        "mode": "PAPER_ONLY",
        "configured": registered,
        "status": status,
        "task_name": task_name,
        "task": task,
        "schedule": schedule,
        "last_execution": cycle,
        "last_market_update": cycle.get("provider_latest_date") if cycle else None,
        "pending_forecasts": metrics["pending"],
        "evaluated_forecasts": metrics["evaluated"],
        "recent_errors": _recent_errors(),
        "execution_observability": execution_status(task_name=task_name),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "message": message,
        "limitations": [
            "El ciclo usa exclusivamente capital virtual y no conecta brokers.",
            "La hora del Programador de tareas depende de la zona horaria configurada en Windows.",
            "Si el equipo está apagado, Windows solo podrá ejecutar la tarea al volver a estar disponible si se habilita esa opción.",
        ],
    }
