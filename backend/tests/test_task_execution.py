import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import pytest

from task_execution import execution_status, list_runs, run_command, start_run
from scripts import run_scheduled_cycle


def _isolated_paths(tmp_path, monkeypatch):
    runs = tmp_path / "runs"
    logs = tmp_path / "logs"
    monkeypatch.setenv("QUANTLAB_AUTOMATION_RUN_DIR", str(runs))
    monkeypatch.setenv("QUANTLAB_AUTOMATION_LOG_DIR", str(logs))
    monkeypatch.setenv("QUANTLAB_AUTOMATION_ENV_PATH", str(tmp_path / "missing.env.local"))
    monkeypatch.setenv("QUANTLAB_AUTOMATION_MAX_LOG_BYTES", "1024")
    return runs, logs


def _python(code: str):
    return [sys.executable, "-c", code]


def test_success_is_confirmed_and_cycle_id_is_recovered(tmp_path, monkeypatch):
    runs, _ = _isolated_paths(tmp_path, monkeypatch)
    outcome = run_command(
        _python('import json; print(json.dumps({"cycle_id":"fixture-cycle"}))'),
        task_name="FixtureTask",
        mode="SIMULATION_ONLY",
        root=runs,
        logs=tmp_path / "logs",
    )

    assert outcome.status == "completed"
    assert outcome.exit_code == 0
    assert outcome.completion_confirmed is True
    assert outcome.cycle_id == "fixture-cycle"
    record = list_runs(task_name="FixtureTask", root=runs)[0]
    assert record["status"] == "completed"
    assert record["completion_confirmed"] is True
    assert record["duration_ms"] is not None


def test_virtual_task_recovers_outer_portfolio_cycle_and_keeps_subcycle_ids(tmp_path, monkeypatch):
    runs, _ = _isolated_paths(tmp_path, monkeypatch)
    code = (
        'import json; '
        'print(json.dumps({"cycle_id":"quantitative-cycle","generated":[],"provider":{}})); '
        'print(json.dumps({"cycle_id":"portfolio-cycle","mode":"PAPER_ONLY",'
        '"portfolios":{},"result":{}}))'
    )
    outcome = run_command(
        _python(code),
        task_name="QuantLabAI-VirtualPortfolioCycle",
        mode="PAPER_ONLY",
        root=runs,
        logs=tmp_path / "logs",
    )

    assert outcome.cycle_id == "portfolio-cycle"
    assert outcome.subcycle_ids == ("quantitative-cycle",)
    record = list_runs(task_name="QuantLabAI-VirtualPortfolioCycle", root=runs)[0]
    assert record["cycle_id"] == "portfolio-cycle"
    assert record["subcycle_ids"] == ["quantitative-cycle"]


def test_known_task_does_not_promote_malformed_nested_cycle_id(tmp_path, monkeypatch):
    runs, _ = _isolated_paths(tmp_path, monkeypatch)
    outcome = run_command(
        _python('import json; print(json.dumps({"cycle_id":"incomplete-cycle","result":{}}))'),
        task_name="QuantLabAI-VirtualPortfolioCycle",
        mode="PAPER_ONLY",
        root=runs,
        logs=tmp_path / "logs",
    )

    assert outcome.cycle_id is None
    assert outcome.subcycle_ids == ("incomplete-cycle",)


def test_prospective_task_selects_its_complete_main_cycle(tmp_path, monkeypatch):
    runs, _ = _isolated_paths(tmp_path, monkeypatch)
    code = (
        'import json; '
        'print(json.dumps({"cycle_id":"prospective-main","status":"completed",'
        '"generated":[],"provider":{"subcycle":{"cycle_id":"prospective-subcycle"}},'
        '"evaluated":0,"waiting":0}))'
    )
    outcome = run_command(
        _python(code),
        task_name="QuantLabAI-ProspectiveCycle",
        mode="SIMULATION_ONLY",
        root=runs,
        logs=tmp_path / "logs",
    )

    assert outcome.cycle_id == "prospective-main"
    assert outcome.subcycle_ids == ("prospective-subcycle",)


def test_failure_preserves_exit_code_and_sanitizes_secret_logs(tmp_path, monkeypatch):
    runs, logs = _isolated_paths(tmp_path, monkeypatch)
    env = os.environ.copy()
    env["OHLC_API_KEY"] = "fixture-secret-key"
    outcome = run_command(
        _python('import sys; print("OHLC_API_KEY=fixture-secret-key", file=sys.stderr); sys.exit(7)'),
        task_name="FixtureFailure",
        mode="SIMULATION_ONLY",
        env=env,
        root=runs,
        logs=logs,
    )

    assert outcome.status == "failed"
    assert outcome.exit_code == 7
    assert outcome.exit_code_hex == "0x00000007"
    record = list_runs(task_name="FixtureFailure", root=runs)[0]
    assert record["completion_confirmed"] is True
    stderr = next((logs / "FixtureFailure").glob("*.stderr.log")).read_text(encoding="utf-8")
    journal = (runs / "FixtureFailure.jsonl").read_text(encoding="utf-8")
    assert "fixture-secret-key" not in stderr
    assert "fixture-secret-key" not in journal
    assert "[REDACTED]" in stderr


def test_interruption_code_is_not_reported_as_success(tmp_path, monkeypatch):
    runs, _ = _isolated_paths(tmp_path, monkeypatch)
    outcome = run_command(
        _python("import sys; sys.exit(130)"),
        task_name="FixtureInterrupted",
        mode="SIMULATION_ONLY",
        root=runs,
        logs=tmp_path / "logs",
    )

    assert outcome.status == "interrupted"
    assert outcome.exit_code_hex == "0x00000082"
    assert list_runs(task_name="FixtureInterrupted", root=runs)[0]["completion_confirmed"] is True


def test_unfinished_start_remains_visible_without_invented_finish(tmp_path, monkeypatch):
    runs, _ = _isolated_paths(tmp_path, monkeypatch)
    handle = start_run("FixtureAborted", mode="PAPER_ONLY", command=_python("pass"), root=runs, logs=tmp_path / "logs")

    status = execution_status(task_name="FixtureAborted", root=runs)
    assert handle.run_id
    assert status["has_unconfirmed_execution"] is True
    assert status["latest"]["status"] == "running"
    assert status["latest"]["completion_confirmed"] is False
    assert status["latest"]["exit_code"] is None


def test_concurrent_runs_keep_a_parseable_append_only_journal(tmp_path, monkeypatch):
    runs, _ = _isolated_paths(tmp_path, monkeypatch)

    def execute(index):
        return run_command(
            _python(f'print("fixture-{index}")'),
            task_name="FixtureConcurrent",
            mode="SIMULATION_ONLY",
            root=runs,
            logs=tmp_path / "logs",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(execute, range(8)))

    assert len(outcomes) == 8
    assert all(item.status == "completed" for item in outcomes)
    records = list_runs(task_name="FixtureConcurrent", root=runs, limit=20)
    assert len(records) == 8
    lines = (runs / "FixtureConcurrent.jsonl").read_text(encoding="utf-8").splitlines()
    assert all(isinstance(json.loads(line), dict) for line in lines)


def test_output_is_bounded_and_logs_are_separate(tmp_path, monkeypatch):
    runs, logs = _isolated_paths(tmp_path, monkeypatch)
    outcome = run_command(
        _python('import sys; print("x" * 10000); print("error", file=sys.stderr)'),
        task_name="FixtureLogs",
        mode="SIMULATION_ONLY",
        root=runs,
        logs=logs,
    )

    assert outcome.status == "completed"
    stdout = next((logs / "FixtureLogs").glob("*.stdout.log"))
    stderr = next((logs / "FixtureLogs").glob("*.stderr.log"))
    assert stdout.exists() and stderr.exists()
    assert stdout.stat().st_size <= 1024
    assert stderr.read_text(encoding="utf-8") == "error\n"
    assert list_runs(task_name="FixtureLogs", root=runs)[0]["log_truncated"] is True


def test_scheduled_wrapper_requires_and_forces_virtual_paper_mode(monkeypatch):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return type("Outcome", (), {"status": "completed", "exit_code": 0})()

    monkeypatch.setattr(run_scheduled_cycle, "run_command", fake_run)
    run_scheduled_cycle.run_target("virtual", python_executable="python-fixture")

    assert "--mode" in captured["command"]
    assert captured["command"][captured["command"].index("--mode") + 1] == "PAPER_ONLY"
    assert captured["mode"] == "PAPER_ONLY"


def test_scheduled_cli_rejects_virtual_mode_without_explicit_paper_only():
    with pytest.raises(SystemExit):
        run_scheduled_cycle.main(["--target", "virtual"])
