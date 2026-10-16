"""Persistent, secret-safe observability for scheduled cycle processes.

The execution journal is deliberately separate from the financial SQLite
databases.  A START event is appended before a child process is created and a
FINISH event is appended only after its exit code is known.  If Windows kills
the wrapper or the child abruptly, the START event remains visible without a
false successful completion.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence
from uuid import uuid4

try:  # pragma: no cover - platform-specific import
    import msvcrt
except ImportError:  # pragma: no cover - exercised on non-Windows CI
    msvcrt = None

try:  # pragma: no cover - platform-specific import
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl
    fcntl = None

try:
    from dotenv import dotenv_values
except ImportError:  # pragma: no cover - python-dotenv is a project dependency
    dotenv_values = None


BACKEND_ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_ROOT = BACKEND_ROOT / "data" / "automation-runs"
DEFAULT_LOG_ROOT = BACKEND_ROOT / "data" / "automation-logs"
DEFAULT_MAX_LOG_BYTES = 5 * 1024 * 1024
INTERRUPTION_CODES = {130, -2, -1073741510, 0xC000013A}
_SECRET_NAME = re.compile(r"(?i)(api[_-]?key|token|secret|password|cookie|authorization)")
_ASSIGNMENT_SECRET = re.compile(
    r"(?i)(api[_-]?key|token|secret|password|cookie|authorization)\s*([:=])\s*([^\s,;]+)"
)
_BEARER_SECRET = re.compile(r"(?i)(bearer\s+)[^\s,;]+")
_PRIVATE_TOKEN = re.compile(r"(?i)\b(?:sk|ghp|glpat)-[A-Za-z0-9_-]{8,}\b")


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime | None = None) -> str:
    return (value or utc_now()).astimezone(timezone.utc).isoformat()


def _safe_component(value: str) -> str:
    result = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return result.strip("._") or "unnamed-task"


def run_root() -> Path:
    return Path(os.environ.get("QUANTLAB_AUTOMATION_RUN_DIR", str(DEFAULT_RUN_ROOT))).expanduser().resolve()


def log_root() -> Path:
    return Path(os.environ.get("QUANTLAB_AUTOMATION_LOG_DIR", str(DEFAULT_LOG_ROOT))).expanduser().resolve()


def max_log_bytes() -> int:
    try:
        return max(1024, int(os.environ.get("QUANTLAB_AUTOMATION_MAX_LOG_BYTES", DEFAULT_MAX_LOG_BYTES)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_LOG_BYTES


def _registry_path(task_name: str, root: Path | None = None) -> Path:
    return (root or run_root()) / f"{_safe_component(task_name)}.jsonl"


def _log_paths(task_name: str, started_at: datetime, root: Path | None = None) -> tuple[Path, Path]:
    directory = (root or log_root()) / _safe_component(task_name)
    date_label = started_at.astimezone(timezone.utc).date().isoformat()
    return directory / f"{date_label}.stdout.log", directory / f"{date_label}.stderr.log"


@contextmanager
def _append_lock(path: Path):
    """Serialize journal appends without using the financial databases."""

    lock_path = path.with_suffix(path.suffix + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        if msvcrt is not None:
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        elif fcntl is not None:  # pragma: no cover - non-Windows fallback
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            try:
                if msvcrt is not None:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                elif fcntl is not None:  # pragma: no cover
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass


def _append_event(task_name: str, payload: Mapping[str, Any], *, root: Path | None = None) -> None:
    path = _registry_path(task_name, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    with _append_lock(path):
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def _secret_values(env: Mapping[str, str] | None = None, env_path: Path | None = None) -> list[str]:
    values: list[str] = []
    source = env or os.environ
    for key, value in source.items():
        if _SECRET_NAME.search(str(key)) and value:
            values.append(str(value))
    configured_path = env_path or Path(os.environ.get("QUANTLAB_AUTOMATION_ENV_PATH", str(BACKEND_ROOT / ".env.local")))
    if dotenv_values is not None and configured_path.is_file():
        try:
            for key, value in dotenv_values(configured_path).items():
                if key and _SECRET_NAME.search(str(key)) and value:
                    values.append(str(value))
        except (OSError, ValueError):
            pass
    return sorted({value for value in values if len(value) >= 4}, key=len, reverse=True)


def redact_text(value: object, *, secrets: Iterable[str] = ()) -> str:
    text = str(value or "")
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[REDACTED]")
    text = _ASSIGNMENT_SECRET.sub(lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]", text)
    text = _BEARER_SECRET.sub(r"\1[REDACTED]", text)
    return _PRIVATE_TOKEN.sub("[REDACTED]", text)


def exit_code_hex(exit_code: int | None) -> str | None:
    if exit_code is None:
        return None
    return f"0x{int(exit_code) & 0xFFFFFFFF:08X}"


def _duration_ms(started_at: datetime, finished_at: datetime) -> float:
    return round(max(0.0, (finished_at - started_at).total_seconds() * 1000), 3)


@dataclass(frozen=True)
class RunHandle:
    run_id: str
    task_name: str
    started_at_utc: str
    started_at: datetime
    wrapper_pid: int
    mode: str
    stdout_path: str
    stderr_path: str
    registry_path: str


def start_run(
    task_name: str,
    *,
    mode: str,
    command: Sequence[str],
    wrapper_pid: int | None = None,
    root: Path | None = None,
    logs: Path | None = None,
    started_at: datetime | None = None,
) -> RunHandle:
    started = started_at or utc_now()
    stdout_path, stderr_path = _log_paths(task_name, started, logs)
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid4())
    pid = int(wrapper_pid or os.getpid())
    record = {
        "event": "START",
        "run_id": run_id,
        "task_name": task_name,
        "started_at_utc": _iso(started),
        "wrapper_pid": pid,
        "pid": pid,
        "child_pid": None,
        "mode": mode,
        "status": "running",
        "finished_at_utc": None,
        "duration_ms": None,
        "exit_code": None,
        "exit_code_hex": None,
        "error": None,
        "cycle_id": None,
        "subcycle_ids": [],
        "completion_confirmed": False,
        "command": [redact_text(item, secrets=_secret_values()) for item in command],
        "stdout_path": str(stdout_path),
        "stderr_path": str(stderr_path),
        "registry_path": str(_registry_path(task_name, root)),
        "log_truncated": False,
    }
    _append_event(task_name, record, root=root)
    return RunHandle(
        run_id=run_id,
        task_name=task_name,
        started_at_utc=record["started_at_utc"],
        started_at=started,
        wrapper_pid=pid,
        mode=mode,
        stdout_path=str(stdout_path),
        stderr_path=str(stderr_path),
        registry_path=str(_registry_path(task_name, root)),
    )


def process_started(handle: RunHandle, child_pid: int, *, root: Path | None = None) -> None:
    _append_event(
        handle.task_name,
        {
            "event": "PROCESS_STARTED",
            "run_id": handle.run_id,
            "task_name": handle.task_name,
            "child_pid": int(child_pid),
            "pid": int(child_pid),
            "status": "running",
        },
        root=root,
    )


def finish_run(
    handle: RunHandle,
    *,
    status: str,
    exit_code: int | None,
    cycle_id: str | None = None,
    subcycle_ids: Sequence[str] = (),
    error: object | None = None,
    log_truncated: bool = False,
    root: Path | None = None,
    finished_at: datetime | None = None,
) -> None:
    finished = finished_at or utc_now()
    _append_event(
        handle.task_name,
        {
            "event": "FINISH",
            "run_id": handle.run_id,
            "task_name": handle.task_name,
            "status": status,
            "finished_at_utc": _iso(finished),
            "duration_ms": _duration_ms(handle.started_at, finished),
            "exit_code": exit_code,
            "exit_code_hex": exit_code_hex(exit_code),
            "error": redact_text(error, secrets=_secret_values()) if error else None,
            "cycle_id": cycle_id,
            "subcycle_ids": list(subcycle_ids),
            "completion_confirmed": True,
            "log_truncated": bool(log_truncated),
        },
        root=root,
    )


def _read_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    result: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except (TypeError, ValueError):
                    continue
                if isinstance(item, dict):
                    result.append(item)
    except OSError:
        return []
    return result


def _fold_events(events: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    folded: dict[str, dict[str, Any]] = {}
    for event in events:
        run_id = str(event.get("run_id") or "")
        if not run_id:
            continue
        current = folded.setdefault(run_id, {})
        current.update({key: value for key, value in event.items() if key != "event"})
        if event.get("event") == "START":
            current.setdefault("completion_confirmed", False)
        elif event.get("event") == "FINISH":
            current["completion_confirmed"] = True
    return folded


def list_runs(*, task_name: str | None = None, limit: int = 50, root: Path | None = None) -> list[dict[str, Any]]:
    directory = root or run_root()
    if task_name:
        paths = [_registry_path(task_name, directory)]
    else:
        try:
            paths = list(directory.glob("*.jsonl"))
        except OSError:
            paths = []
    events: list[dict[str, Any]] = []
    for path in paths:
        events.extend(_read_events(path))
    records = list(_fold_events(events).values())
    records.sort(key=lambda item: str(item.get("started_at_utc") or ""), reverse=True)
    return records[: max(1, min(int(limit), 500))]


def execution_status(*, task_name: str, limit: int = 20, root: Path | None = None) -> dict[str, Any]:
    records = list_runs(task_name=task_name, limit=limit, root=root)
    latest = records[0] if records else None
    unfinished = [item for item in records if not item.get("completion_confirmed")]
    failures = [item for item in records if item.get("status") in {"failed", "interrupted"}]
    return {
        "latest": latest,
        "runs": records,
        "unfinished": unfinished,
        "recent_failures": failures[:5],
        "has_unconfirmed_execution": bool(unfinished),
        "source": "persistent_jsonl_journal",
        "limitations": [
            "Una finalizaciÃ³n forzada puede dejar solo el evento START; no se inventa un cÃ³digo de salida.",
            "El historial del Programador de tareas de Windows es independiente de este registro.",
        ],
    }


class _CappedLog:
    def __init__(self, path: Path, *, secrets: Iterable[str], limit: int):
        self.path = path
        self.secrets = tuple(secrets)
        self.limit = limit
        self.lock = threading.Lock()
        self.truncated = False
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, data: bytes) -> None:
        if not data:
            return
        text = redact_text(data.decode("utf-8", errors="replace"), secrets=self.secrets)
        encoded = text.encode("utf-8")
        with self.lock:
            current = self.path.stat().st_size if self.path.exists() else 0
            if current >= self.limit:
                self.truncated = True
                return
            remaining = self.limit - current
            if len(encoded) > remaining:
                encoded = encoded[:remaining]
                self.truncated = True
            with self.path.open("ab") as handle:
                handle.write(encoded)
                handle.flush()


def _json_documents(chunks: Sequence[str]) -> list[dict[str, Any]]:
    """Decode complete JSON objects from concatenated child output.

    Scheduled wrappers can emit more than one JSON document (for example a
    quantitative subcycle followed by the virtual-portfolio cycle).  Output
    arrives in arbitrary chunks, so inspecting each chunk independently can
    select an incomplete or unrelated ``cycle_id``.  Non-JSON log text is
    skipped without making up a cycle identifier.
    """

    text = "".join(chunks)
    decoder = json.JSONDecoder()
    documents: list[dict[str, Any]] = []
    cursor = 0
    while cursor < len(text):
        opening = text.find("{", cursor)
        if opening < 0:
            break
        try:
            value, end = decoder.raw_decode(text, opening)
        except (TypeError, ValueError, json.JSONDecodeError):
            cursor = opening + 1
            continue
        if isinstance(value, dict):
            documents.append(value)
        cursor = max(end, opening + 1)
    return documents


def _nested_cycle_ids(value: object) -> list[str]:
    """Return cycle identifiers in a JSON document in traversal order."""

    found: list[str] = []
    if isinstance(value, dict):
        candidate = value.get("cycle_id")
        if isinstance(candidate, str) and candidate.strip():
            found.append(candidate.strip())
        for child in value.values():
            found.extend(_nested_cycle_ids(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_nested_cycle_ids(child))
    return found


def _is_main_cycle_document(document: Mapping[str, Any], *, task_name: str | None, mode: str | None) -> bool:
    """Identify the outer cycle document for a known scheduled target."""

    task = (task_name or "").lower()
    execution_mode = (mode or "").upper()
    virtual_target = "virtualportfoliocycle" in task or execution_mode == "PAPER_ONLY"
    prospective_target = "prospectivecycle" in task or execution_mode == "SIMULATION_ONLY"
    if virtual_target:
        return (
            isinstance(document.get("cycle_id"), str)
            and isinstance(document.get("portfolios"), dict)
            and isinstance(document.get("result"), dict)
            and document.get("mode") in {"PAPER_ONLY", "DRY_RUN"}
        )
    if prospective_target:
        return (
            isinstance(document.get("cycle_id"), str)
            and "generated" in document
            and ("provider" in document or "evaluated" in document or "waiting" in document)
        )
    return False


def _cycle_ids_from_output(
    chunks: Sequence[str],
    *,
    task_name: str | None = None,
    mode: str | None = None,
) -> tuple[str | None, tuple[str, ...]]:
    documents = _json_documents(chunks)
    all_ids: list[str] = []
    for document in documents:
        all_ids.extend(_nested_cycle_ids(document))

    def unique(values: Iterable[str]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(value for value in values if value))

    # A generic child process may legitimately be run with SIMULATION_ONLY or
    # PAPER_ONLY in tests/tools, so strict malformed-output handling is tied to
    # the known Scheduler task name.  The mode still helps classify its main
    # document when a real task name is supplied.
    known_target = "virtualportfoliocycle" in (task_name or "").lower() or "prospectivecycle" in (task_name or "").lower()
    main_candidates = unique(
        str(document["cycle_id"])
        for document in documents
        if _is_main_cycle_document(document, task_name=task_name, mode=mode)
    )
    if main_candidates:
        main_id = main_candidates[0] if len(main_candidates) == 1 else None
    elif known_target:
        # A known task with malformed, incomplete, or ambiguous output must
        # not inherit a nested cycle id as if it were the main cycle.
        main_id = None
    else:
        # Backward-compatible fallback for generic one-document test/tools.
        top_level_ids = unique(
            str(document["cycle_id"])
            for document in documents
            if isinstance(document.get("cycle_id"), str) and document.get("cycle_id")
        )
        main_id = top_level_ids[0] if len(top_level_ids) == 1 else None
    return main_id, tuple(value for value in unique(all_ids) if value != main_id)


def _cycle_id_from_output(
    chunks: Sequence[str],
    *,
    task_name: str | None = None,
    mode: str | None = None,
) -> str | None:
    return _cycle_ids_from_output(chunks, task_name=task_name, mode=mode)[0]


@dataclass(frozen=True)
class CommandOutcome:
    run_id: str
    status: str
    exit_code: int | None
    exit_code_hex: str | None
    cycle_id: str | None
    duration_ms: float | None
    completion_confirmed: bool
    subcycle_ids: tuple[str, ...] = ()


def run_command(
    command: Sequence[str],
    *,
    task_name: str,
    mode: str,
    cwd: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    root: Path | None = None,
    logs: Path | None = None,
) -> CommandOutcome:
    """Run one child process with durable, bounded stdout/stderr logs."""

    child_env = dict(env or os.environ)
    secrets = _secret_values(child_env)
    handle = start_run(task_name, mode=mode, command=command, root=root, logs=logs)
    stdout_log = _CappedLog(Path(handle.stdout_path), secrets=secrets, limit=max_log_bytes())
    stderr_log = _CappedLog(Path(handle.stderr_path), secrets=secrets, limit=max_log_bytes())
    process: subprocess.Popen[bytes] | None = None
    output_chunks: list[str] = []
    error_chunks: list[str] = []
    try:
        process = subprocess.Popen(
            list(command),
            cwd=str(cwd) if cwd else None,
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        process_started(handle, process.pid, root=root)

        def drain(stream, writer: _CappedLog, collector: list[str]) -> None:
            while True:
                block = stream.read(4096)
                if not block:
                    break
                writer.write(block)
                if len(collector) < 64:
                    collector.append(redact_text(block.decode("utf-8", errors="replace"), secrets=secrets))

        stdout_thread = threading.Thread(target=drain, args=(process.stdout, stdout_log, output_chunks), daemon=True)
        stderr_thread = threading.Thread(target=drain, args=(process.stderr, stderr_log, error_chunks), daemon=True)
        stdout_thread.start()
        stderr_thread.start()
        try:
            exit_code = process.wait()
        except KeyboardInterrupt:
            if process.poll() is None:
                process.terminate()
                try:
                    exit_code = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    exit_code = process.wait()
            else:
                exit_code = process.returncode
            status = "interrupted"
        else:
            status = "interrupted" if exit_code in INTERRUPTION_CODES else ("completed" if exit_code == 0 else "failed")
        stdout_thread.join(timeout=10)
        stderr_thread.join(timeout=10)
        cycle_id, subcycle_ids = _cycle_ids_from_output(
            output_chunks,
            task_name=task_name,
            mode=mode,
        )
        error = "\n".join(error_chunks[-3:]).strip() if status != "completed" else None
        finish_run(
            handle,
            status=status,
            exit_code=exit_code,
            cycle_id=cycle_id,
            subcycle_ids=subcycle_ids,
            error=error,
            log_truncated=stdout_log.truncated or stderr_log.truncated,
            root=root,
        )
        latest = list_runs(task_name=task_name, limit=1, root=root)[0]
        return CommandOutcome(
            run_id=handle.run_id,
            status=status,
            exit_code=exit_code,
            exit_code_hex=exit_code_hex(exit_code),
            cycle_id=cycle_id,
            duration_ms=latest.get("duration_ms"),
            completion_confirmed=True,
            subcycle_ids=subcycle_ids,
        )
    except KeyboardInterrupt:
        finish_run(handle, status="interrupted", exit_code=None, error="KeyboardInterrupt", root=root)
        return CommandOutcome(handle.run_id, "interrupted", None, None, None, None, True)
    except OSError as exc:
        finish_run(handle, status="failed", exit_code=None, error=exc, root=root)
        return CommandOutcome(handle.run_id, "failed", None, None, None, None, True)

