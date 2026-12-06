from datetime import datetime, date, time, timezone
from types import SimpleNamespace
import urllib.error
import urllib.request

import pytest

import automation
import main
from ml_evaluation_store import list_cycles, save_cycle
from scripts import run_prospective_cycle as cycle
from scripts.import_ohlc_point_in_time import _request_json


def test_cycle_registry_is_append_only_and_idempotent(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "cycles.sqlite3"))
    payload = {
        "cycle_id": "cycle-fixture-1",
        "started_at_utc": "2026-10-13T21:15:00+00:00",
        "completed_at_utc": "2026-10-13T21:15:02+00:00",
        "duration_ms": 2000,
        "status": "completed",
        "latest_session": "2026-10-13",
        "provider": {"provider_latest_date": "2026-10-13", "new_session_available": True},
        "generated": [{"forecast_id": "fixture-forecast"}],
        "evaluated": 1,
        "waiting": 2,
        "errors": [],
    }
    first = save_cycle(payload)
    retry = save_cycle({**payload, "status": "retryable_failure"})
    assert retry["cycle_id"] == first["cycle_id"]
    assert retry["status"] == "completed"
    assert len(list_cycles()) == 1
    assert first["quotes_updated"] is True


def test_provider_requires_complete_common_date_and_retries_failures(monkeypatch):
    monkeypatch.setenv("OHLC_API_KEY", "fixture-key-never-printed")
    monkeypatch.setenv("QUANTLAB_PROVIDER_RETRIES", "2")
    monkeypatch.setenv("QUANTLAB_PROVIDER_RETRY_DELAY_SECONDS", "0")
    calls = {"count": 0}

    def failing_download(*_args, **_kwargs):
        calls["count"] += 1
        raise RuntimeError("HTTP 503 fixture failure")

    monkeypatch.setattr(cycle, "download_raw_bars", failing_download)
    with pytest.raises(RuntimeError, match="HTTP 503"):
        cycle.probe_provider_complete(
            date(2026, 10, 12),
            SimpleNamespace(date=lambda: date(2026, 10, 13), time=lambda: time(18, 0)),
        )
    assert calls["count"] == 2
    assert "fixture-key-never-printed" not in cycle._safe_error(RuntimeError("fixture-key-never-printed"))


def test_http_error_is_summarized_without_secret(monkeypatch):
    secret = "fixture-http-key-never-printed"

    def rejected_request(*_args, **_kwargs):
        raise urllib.error.HTTPError("https://api.ohlc.io", 403, "fixture", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", rejected_request)
    with pytest.raises(RuntimeError, match="no autorizado") as raised:
        _request_json("https://api.ohlc.io/v1/eod", secret, {"symbol": "AAPL"})
    assert secret not in str(raised.value)


def test_provider_incomplete_fixture_is_not_ready(monkeypatch):
    monkeypatch.setenv("OHLC_API_KEY", "fixture-key")
    monkeypatch.setenv("QUANTLAB_PROVIDER_RETRIES", "1")
    rows = {
        "AAPL": [{"date": "2026-10-13"}],
        "MSFT": [{"date": "2026-10-13"}],
        "NVDA": [],
    }
    monkeypatch.setattr(cycle, "download_raw_bars", lambda symbol, *_args: rows[symbol])
    result = cycle.probe_provider_complete(
        date(2026, 10, 12),
        SimpleNamespace(date=lambda: date(2026, 10, 13), time=lambda: time(18, 0)),
    )
    assert result["provider_ready"] is False
    assert result["missing_symbols"] == ["NVDA"]
    assert result["new_session_available"] is False


def test_provider_stale_after_close_does_not_generate_a_new_forecast(monkeypatch):
    monkeypatch.setenv("OHLC_API_KEY", "fixture-key")
    monkeypatch.setenv("QUANTLAB_PROVIDER_RETRIES", "1")
    monkeypatch.setattr(
        cycle,
        "download_raw_bars",
        lambda _symbol, *_args: [{"date": "2026-10-12"}],
    )
    result = cycle.probe_provider_complete(
        date(2026, 10, 12),
        SimpleNamespace(date=lambda: date(2026, 10, 13), time=lambda: time(18, 0)),
    )
    assert result["provider_ready"] is False
    assert result["reason"]


def test_weekend_cycle_does_not_generate_forecasts(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "weekend.sqlite3"))
    monkeypatch.setattr(cycle, "LOCK_PATH", tmp_path / "cycle.lock")
    monkeypatch.setattr(cycle, "LOG_PATH", tmp_path / "cycle.log")
    monkeypatch.setattr(cycle, "current_new_york_datetime", lambda: datetime(2026, 10, 17, 12, tzinfo=timezone.utc))
    monkeypatch.setattr(cycle, "load_temporal_dataset", lambda: SimpleNamespace(rows=[{"date": "2026-10-16"}], metadata={}))
    monkeypatch.setattr(cycle, "forecast_metrics", lambda: {"evaluated": 0, "pending": 0})
    outcome = cycle.main()
    assert outcome["status"] == "waiting_for_market"
    assert outcome["generated"] == []
    assert list_cycles(10)[0]["status"] == "waiting_for_market"


def test_process_lock_reports_a_second_process_without_running_it(tmp_path, monkeypatch):
    monkeypatch.setattr(cycle, "LOCK_PATH", tmp_path / "cycle.lock")
    original_locking = cycle.msvcrt.locking
    calls = {"count": 0}

    def lock_once_then_fail(handle, mode, size):
        if mode == cycle.msvcrt.LK_NBLCK:
            calls["count"] += 1
            if calls["count"] > 1:
                raise OSError("fixture lock held")
        return original_locking(handle, mode, size)

    monkeypatch.setattr(cycle.msvcrt, "locking", lock_once_then_fail)
    with cycle.process_lock():
        with pytest.raises(RuntimeError, match="otra ejecuci"):
            with cycle.process_lock():
                pass


def test_automation_status_never_claims_active_without_scheduler_task(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "automation.sqlite3"))
    monkeypatch.setattr(automation, "AUTOMATION_MARKER", tmp_path / "missing-marker.json")
    monkeypatch.setattr(automation, "query_task", lambda _task_name: {"verification": "absent", "exists": False, "source": "fixture"})
    status = automation.automation_status()
    assert status["configured"] is False
    assert status["status"] == "absent"
    assert status["last_execution"] is None


def test_api_automation_endpoint_is_read_only_and_paper_only(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_ML_EVALUATIONS_DB", str(tmp_path / "api-automation.sqlite3"))
    monkeypatch.setattr(main, "automation_status", lambda: {
        "configured": False,
        "status": "not_configured",
        "mode": "PAPER_ONLY",
    })
    result = main.agent_automation()
    assert result["configured"] is False
    assert result["mode"] == "PAPER_ONLY"


def test_latest_confirmed_date_after_close_on_nyse_session():
    now_et = SimpleNamespace(date=lambda: date(2026, 11, 25), time=lambda: time(17, 30))
    assert cycle._latest_confirmed_date(now_et, date(2026, 11, 17)) == date(2026, 11, 25)


def test_latest_confirmed_date_before_close_returns_previous_nyse_session():
    # 2026-11-27 is the Friday after Thanksgiving (2026-11-26 is a NYSE holiday).
    now_et = SimpleNamespace(date=lambda: date(2026, 11, 27), time=lambda: time(15, 2))
    assert cycle._latest_confirmed_date(now_et, date(2026, 11, 17)) == date(2026, 11, 25)


def test_latest_confirmed_date_on_weekend_and_holiday_returns_previous_nyse_session():
    sunday_et = SimpleNamespace(date=lambda: date(2026, 12, 6), time=lambda: time(18, 19))
    assert cycle._latest_confirmed_date(sunday_et, date(2026, 11, 17)) == date(2026, 12, 4)

    thanksgiving_et = SimpleNamespace(date=lambda: date(2026, 11, 26), time=lambda: time(19, 30))
    assert cycle._latest_confirmed_date(thanksgiving_et, date(2026, 11, 17)) == date(2026, 11, 25)


def test_probe_provider_complete_before_close_accepts_previous_confirmed_session(monkeypatch):
    monkeypatch.setenv("OHLC_API_KEY", "fixture-key")
    monkeypatch.setenv("QUANTLAB_PROVIDER_RETRIES", "1")
    rows = [{"date": "2026-11-17"}, {"date": "2026-11-25"}]
    monkeypatch.setattr(cycle, "download_raw_bars", lambda _symbol, *_args: rows)
    result = cycle.probe_provider_complete(
        date(2026, 11, 17),
        SimpleNamespace(date=lambda: date(2026, 11, 27), time=lambda: time(15, 2)),
    )
    assert result["confirmed_limit"] == "2026-11-25"
    assert result["provider_latest_date"] == "2026-11-25"
    assert result["provider_ready"] is True
    assert result["new_session_available"] is True
