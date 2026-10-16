from __future__ import annotations

import automation
import windows_scheduler
from scripts.run_virtual_portfolio_cycle import parse_mode


def test_scheduler_query_uses_registered_task_definition_when_runtime_api_is_denied(monkeypatch):
    monkeypatch.setattr(
        windows_scheduler,
        "_query_with_powershell",
        lambda _name: {"verification": "unverifiable", "_fallback": True, "error": "Access denied"},
    )
    monkeypatch.setattr(
        windows_scheduler,
        "_query_with_schtasks",
        lambda _name: {"verification": "unverifiable", "error": "access denied"},
    )
    monkeypatch.setattr(
        windows_scheduler,
        "_query_task_file",
        lambda _name: {
            "verification": "registered",
            "exists": True,
            "enabled": True,
            "state": "Ready",
            "next_run_time": "2026-10-14T22:30:00Z",
            "source": "task_file_xml",
        },
    )
    result = windows_scheduler.query_task("QuantLabAI-ProspectiveCycle")
    assert result["verification"] == "registered"
    assert result["enabled"] is True
    assert result["source"] == "task_file_xml"


def test_scheduler_query_failure_is_not_reported_as_absent(monkeypatch):
    monkeypatch.setattr(
        windows_scheduler,
        "_query_with_powershell",
        lambda _name: {"verification": "unverifiable", "_fallback": True, "error": "permission"},
    )
    monkeypatch.setattr(
        windows_scheduler,
        "_query_with_schtasks",
        lambda _name: {"verification": "unverifiable", "error": "permission"},
    )
    monkeypatch.setattr(
        windows_scheduler,
        "_query_task_file",
        lambda _name: {"verification": "unverifiable", "exists": None, "error": "permission"},
    )
    result = windows_scheduler.query_task("QuantLabAI-ProspectiveCycle")
    assert result["verification"] == "unverifiable"
    assert result["exists"] is None


def test_api_status_uses_scheduler_even_without_marker(monkeypatch):
    monkeypatch.setattr(automation, "_load_marker", lambda: None)
    monkeypatch.setattr(
        automation,
        "query_task",
        lambda _name: {
            "verification": "registered",
            "exists": True,
            "enabled": True,
            "state": "Ready",
            "next_run_time": "2026-10-14T22:30:00Z",
            "source": "task_file_xml",
        },
    )
    monkeypatch.setattr(automation, "latest_cycle", lambda: None)
    monkeypatch.setattr(automation, "forecast_metrics", lambda: {"pending": 4, "evaluated": 3})
    monkeypatch.setattr(automation, "list_cycles", lambda _limit: [])
    result = automation.automation_status()
    assert result["configured"] is True
    assert result["status"] == "registered"
    assert result["schedule"]["next_run_time"] == "2026-10-14T22:30:00Z"
    assert result["pending_forecasts"] == 4


def test_virtual_cycle_mode_is_explicit_for_scheduled_invocations(monkeypatch):
    monkeypatch.setenv("QUANTLAB_VIRTUAL_AUTOMATION_MODE", "DRY_RUN")
    assert parse_mode(["--mode", "PAPER_ONLY"]) == "PAPER_ONLY"
    assert parse_mode([]) == "DRY_RUN"
