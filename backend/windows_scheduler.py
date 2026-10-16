"""Read-only Windows Task Scheduler inspection.

The installers remain responsible for registering tasks.  This module only
queries the local scheduler and deliberately distinguishes an absent task
from a scheduler query that could not be verified.
"""
from __future__ import annotations

import base64
import csv
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any
import xml.etree.ElementTree as ET


def _safe_error(value: object) -> str:
    message = str(value or "").strip().replace("\r", " ").replace("\n", " ")
    return re.sub(r"(?i)(api[_-]?key|token|secret|password)=([^\s&;]+)", r"\1=[REDACTED]", message)[:300]


def _powershell_script(task_name: str) -> str:
    encoded_name = json.dumps(task_name)
    return f"""
$ErrorActionPreference = 'Stop'
$task = Get-ScheduledTask -TaskName {encoded_name} -TaskPath '\\' -ErrorAction Stop
$info = Get-ScheduledTaskInfo -TaskName {encoded_name} -TaskPath '\\' -ErrorAction Stop
[ordered]@{{
  task_name = $task.TaskName
  state = [string]$task.State
  enabled = [bool]$task.Settings.Enabled
  last_run_time = if ($info.LastRunTime -and $info.LastRunTime.Year -gt 1) {{ $info.LastRunTime.ToString('o') }} else {{ $null }}
  next_run_time = if ($info.NextRunTime -and $info.NextRunTime.Year -gt 1) {{ $info.NextRunTime.ToString('o') }} else {{ $null }}
  last_task_result = [int64]$info.LastTaskResult
}} | ConvertTo-Json -Compress
"""


def _query_with_powershell(task_name: str) -> dict[str, Any]:
    script = _powershell_script(task_name)
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"verification": "unverifiable", "source": "powershell", "error": _safe_error(exc), "_fallback": True}
    stdout = completed.stdout.strip()
    stderr = completed.stderr.strip()
    if completed.returncode != 0:
        combined = f"{stdout} {stderr}".lower()
        if any(token in combined for token in ("cannot find", "not found", "0x80070002", "no se encuentra")):
            return {"verification": "absent", "source": "powershell", "exists": False}
        return {"verification": "unverifiable", "source": "powershell", "error": _safe_error(stderr or stdout or f"exit_{completed.returncode}"), "_fallback": True}
    try:
        payload = json.loads(stdout)
    except (TypeError, ValueError) as exc:
        return {"verification": "unverifiable", "source": "powershell", "error": _safe_error(exc), "_fallback": True}
    if not isinstance(payload, dict):
        return {"verification": "unverifiable", "source": "powershell", "error": "Respuesta no estructurada del Programador de tareas.", "_fallback": True}
    return {
        "verification": "registered",
        "source": "powershell",
        "exists": True,
        "task_name": payload.get("task_name") or task_name,
        "state": payload.get("state"),
        "enabled": bool(payload.get("enabled")),
        "last_run_time": payload.get("last_run_time"),
        "next_run_time": payload.get("next_run_time"),
        "last_task_result": payload.get("last_task_result"),
    }


def _schtasks_path() -> str:
    system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR")
    if system_root:
        candidate = Path(system_root) / "System32" / "schtasks.exe"
        if candidate.is_file():
            return str(candidate)
    return "schtasks.exe"


def _parse_schtasks_csv(stdout: str, task_name: str) -> dict[str, Any] | None:
    rows = list(csv.reader(io.StringIO(stdout)))
    if not rows or not rows[0]:
        return None
    row = rows[0]
    if len(row) < 6:
        return None
    return {
        "verification": "registered",
        "source": "schtasks",
        "exists": True,
        "task_name": row[0] or task_name,
        "next_run_time": row[1] or None,
        "state": row[2] or None,
        "last_run_time": row[4] or None,
        "last_task_result": _parse_int(row[5]),
        "enabled": None,
    }


def _parse_int(value: object) -> int | None:
    try:
        text = str(value).strip()
        return int(text, 0) if text else None
    except (TypeError, ValueError):
        return None


def _merge_xml_fields(result: dict[str, Any], xml_text: str) -> None:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return
    enabled = root.findtext(".//Settings/Enabled")
    if enabled is not None:
        result["enabled"] = enabled.strip().lower() == "true"
    trigger = root.find(".//CalendarTrigger")
    if trigger is None:
        trigger = root.find(".//TimeTrigger")
    if trigger is not None and result.get("schedule") is None:
        result["schedule"] = {
            "start_boundary": trigger.findtext("StartBoundary"),
            "frequency": "daily" if trigger.find("ScheduleByDay") is not None else "scheduled",
        }


def _query_task_file(task_name: str) -> dict[str, Any]:
    """Inspect the local registered task definition when runtime APIs deny access."""

    system_root = os.environ.get("SystemRoot") or os.environ.get("WINDIR") or r"C:\Windows"
    if Path(task_name).name != task_name or any(part in task_name for part in ("/", "\\", "..")):
        return {"verification": "unverifiable", "source": "task_file_xml", "exists": None, "error": "Nombre de tarea no válido."}
    tasks_dir = Path(system_root) / "System32" / "Tasks"
    path = tasks_dir / task_name
    try:
        file_exists = path.is_file()
    except OSError as exc:
        return {"verification": "unverifiable", "source": "task_file_xml", "exists": None, "error": _safe_error(exc)}
    if not file_exists:
        try:
            names = {item.name for item in tasks_dir.iterdir()}
        except OSError as exc:
            return {"verification": "unverifiable", "source": "task_file_xml", "exists": None, "error": _safe_error(exc)}
        if task_name not in names:
            return {"verification": "absent", "source": "task_file_xml", "exists": False}
        return {"verification": "unverifiable", "source": "task_file_xml", "exists": None, "error": "No se pudo leer la definición local de la tarea."}
    try:
        root = ET.fromstring(path.read_bytes())
    except (OSError, ET.ParseError) as exc:
        return {"verification": "unverifiable", "source": "task_file_xml", "exists": None, "error": _safe_error(exc)}
    enabled_node = next((node for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "Enabled"), None)
    trigger = next((node for node in root.iter() if node.tag.rsplit("}", 1)[-1] in {"CalendarTrigger", "TimeTrigger"}), None)
    start_node = None
    if trigger is not None:
        start_node = next((node for node in trigger.iter() if node.tag.rsplit("}", 1)[-1] == "StartBoundary"), None)
    start_boundary = start_node.text if start_node is not None else None
    next_run = None
    if start_boundary:
        try:
            parsed = datetime.fromisoformat(start_boundary.replace("Z", "+00:00"))
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            while parsed <= now:
                parsed += timedelta(days=1)
            next_run = parsed.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        except ValueError:
            next_run = None
    enabled = (enabled_node is None or str(enabled_node.text).strip().lower() == "true")
    return {
        "verification": "registered",
        "source": "task_file_xml",
        "exists": True,
        "task_name": task_name,
        "state": "Ready" if enabled else "Disabled",
        "enabled": enabled,
        "last_run_time": None,
        "next_run_time": next_run,
        "last_task_result": None,
        "runtime_state_verifiable": False,
        "definition_start_boundary": start_boundary,
    }


def _query_with_schtasks(task_name: str) -> dict[str, Any]:
    executable = _schtasks_path()
    try:
        completed = subprocess.run(
            [executable, "/Query", "/TN", task_name, "/V", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return {"verification": "unverifiable", "source": "schtasks", "error": _safe_error(exc)}
    stdout = completed.stdout.strip()
    stderr = completed.stderr.strip()
    if completed.returncode != 0:
        combined = f"{stdout} {stderr}".lower()
        if any(token in combined for token in ("cannot find", "not found", "0x80070002", "no se encuentra")):
            return {"verification": "absent", "source": "schtasks", "exists": False}
        return {"verification": "unverifiable", "source": "schtasks", "error": _safe_error(stderr or stdout or f"exit_{completed.returncode}")}
    parsed = _parse_schtasks_csv(stdout, task_name)
    if parsed is None:
        return {"verification": "unverifiable", "source": "schtasks", "error": "Respuesta CSV no interpretable del Programador de tareas."}
    try:
        xml = subprocess.run(
            [executable, "/Query", "/TN", task_name, "/XML"],
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if xml.returncode == 0:
            _merge_xml_fields(parsed, xml.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    return parsed


def query_task(task_name: str) -> dict[str, Any]:
    """Return a normalized, read-only scheduler observation."""

    if os.name != "nt":
        return {
            "verification": "unverifiable",
            "source": "unsupported_platform",
            "exists": None,
            "error": "El Programador de tareas solo puede verificarse en Windows.",
        }
    powershell = _query_with_powershell(task_name)
    if not powershell.pop("_fallback", False):
        if powershell.get("verification") == "absent":
            task_file = _query_task_file(task_name)
            return task_file if task_file.get("verification") == "registered" else powershell
        return powershell
    schtasks = _query_with_schtasks(task_name)
    if schtasks.get("verification") != "unverifiable":
        if schtasks.get("verification") == "absent":
            task_file = _query_task_file(task_name)
            return task_file if task_file.get("verification") == "registered" else schtasks
        return schtasks
    task_file = _query_task_file(task_name)
    if task_file.get("verification") == "registered":
        return task_file
    return {
        "verification": "unverifiable",
        "source": "powershell+schtasks",
        "exists": None,
        "error": _safe_error(schtasks.get("error") or powershell.get("error") or "No se pudo consultar el Programador de tareas."),
    }
