"""Persistencia append-only de decisiones del coordinador multiagente.

El coordinador es deliberadamente independiente de las bases históricas del
laboratorio.  Una decisión se guarda una sola vez; los resultados posteriores
se agregan en una tabla de eventos separada y nunca reescriben el documento
original.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator, Mapping
from uuid import UUID


DEFAULT_COORDINATOR_DB = Path(__file__).resolve().parent / "data" / "multiagent.sqlite3"


class CoordinationConflictError(ValueError):
    """El identificador ya existe con un documento diferente."""


class OperationalContextConflictError(ValueError):
    """El contexto operativo existe, pero sus evidencias no son reutilizables."""


def coordinator_db_path() -> Path:
    configured = Path(os.environ.get("QUANTLAB_COORDINATOR_DB", str(DEFAULT_COORDINATOR_DB)))
    return configured if configured.is_absolute() else Path(__file__).resolve().parent / configured


@contextmanager
def _connection(*, immediate: bool = False) -> Iterator[sqlite3.Connection]:
    path = coordinator_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    try:
        if immediate:
            connection.execute("BEGIN IMMEDIATE")
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize() -> None:
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS coordination_decisions (
                decision_id TEXT PRIMARY KEY,
                created_at_utc TEXT NOT NULL,
                symbol TEXT NOT NULL,
                target_session TEXT NOT NULL,
                status TEXT NOT NULL,
                final_decision TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS coordination_outcomes (
                evaluation_id TEXT PRIMARY KEY,
                decision_id TEXT NOT NULL,
                evaluated_at_utc TEXT NOT NULL,
                outcome_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL,
                FOREIGN KEY(decision_id) REFERENCES coordination_decisions(decision_id)
            );
            CREATE INDEX IF NOT EXISTS idx_coordination_created
                ON coordination_decisions(created_at_utc DESC);
            CREATE INDEX IF NOT EXISTS idx_coordination_symbol_target
                ON coordination_decisions(symbol, target_session);
            CREATE TABLE IF NOT EXISTS coordination_context_claims (
                symbol TEXT NOT NULL,
                target_session TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                decision_id TEXT NOT NULL,
                claimed_at_utc TEXT NOT NULL,
                evidence_sha256 TEXT,
                evidence_status TEXT NOT NULL DEFAULT 'unverifiable',
                PRIMARY KEY(symbol, target_session, policy_version)
            );
            CREATE INDEX IF NOT EXISTS idx_coordination_claim_decision
                ON coordination_context_claims(decision_id);
            CREATE INDEX IF NOT EXISTS idx_coordination_outcome_decision
                ON coordination_outcomes(decision_id);
            CREATE UNIQUE INDEX IF NOT EXISTS uq_coordination_outcome_decision
                ON coordination_outcomes(decision_id);
            CREATE TABLE IF NOT EXISTS coordination_cycles (
                cycle_id TEXT PRIMARY KEY,
                started_at_utc TEXT NOT NULL,
                completed_at_utc TEXT,
                duration_seconds REAL,
                status TEXT NOT NULL,
                latest_session TEXT,
                target_session TEXT,
                provider_json TEXT NOT NULL,
                news_json TEXT NOT NULL,
                policies_json TEXT NOT NULL,
                errors_json TEXT NOT NULL,
                result_json TEXT NOT NULL,
                content_sha256 TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_coordination_cycles_started
                ON coordination_cycles(started_at_utc DESC);
            """
        )
        columns = {
            str(row[1])
            for row in connection.execute("PRAGMA table_info(coordination_context_claims)").fetchall()
        }
        if "evidence_sha256" not in columns:
            connection.execute("ALTER TABLE coordination_context_claims ADD COLUMN evidence_sha256 TEXT")
        if "evidence_status" not in columns:
            connection.execute(
                "ALTER TABLE coordination_context_claims "
                "ADD COLUMN evidence_status TEXT NOT NULL DEFAULT 'unverifiable'"
            )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def content_sha256(value: Mapping[str, Any]) -> str:
    return hashlib.sha256(_json(dict(value)).encode("utf-8")).hexdigest()


_VOLATILE_EVIDENCE_KEYS = {
    "created_at_utc",
    "persisted_at_utc",
    "generated_at_utc",
    "analyzed_at_utc",
    "analysis_id",
    "decision_timestamp_utc",
    "cutoff_utc",
    "first_observed_through",
}
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}\Z")


def _sha256_reference(value: Any) -> str | None:
    """Return a canonical SHA-256 reference or mark it unverifiable.

    Dataset identifiers, model identifiers and arbitrary provenance labels are
    deliberately not accepted here.  Only the fields whose schema name is
    ``sha256`` may become verified evidence references.
    """

    if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
        return None
    return value.lower()


def _stable_evidence_projection(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            key: _stable_evidence_projection(item)
            for key, item in value.items()
            if key not in _VOLATILE_EVIDENCE_KEYS
        }
    if isinstance(value, list):
        return [_stable_evidence_projection(item) for item in value]
    return value


def evidence_fingerprint(payload: Mapping[str, Any]) -> tuple[str | None, str]:
    """Hash stable, provenance-bearing inputs used by an operational decision.

    A deterministic hash is only returned when all three reports and the
    loaded dataset expose a non-empty SHA-256 reference.  Missing provenance
    is represented explicitly as ``unverifiable`` and is never silently
    treated as an equal retry.
    """

    reports = payload.get("reports")
    alignment = payload.get("temporal_alignment")
    dataset = payload.get("dataset")
    data_hashes = payload.get("data_hashes")
    missing = not isinstance(reports, Mapping) or not isinstance(alignment, Mapping)
    dataset_sha256 = _sha256_reference(dataset.get("sha256")) if isinstance(dataset, Mapping) else None
    if dataset_sha256 is None:
        missing = True
    if not isinstance(data_hashes, Mapping):
        missing = True
        normalized_data_hashes: dict[str, str] = {}
    else:
        normalized_data_hashes = {}
        for name in ("quantitative", "news", "market"):
            reference = _sha256_reference(data_hashes.get(name))
            if reference is None:
                missing = True
            else:
                normalized_data_hashes[name] = reference
    normalized_reports = _stable_evidence_projection(reports) if isinstance(reports, Mapping) else {}
    if isinstance(reports, Mapping):
        for name in ("quantitative", "news", "market"):
            report = reports.get(name)
            reference = report.get("dataset") if isinstance(report, Mapping) else None
            report_sha256 = _sha256_reference(reference.get("sha256")) if isinstance(reference, Mapping) else None
            if report_sha256 is None:
                missing = True
            else:
                normalized_reports[name]["dataset"]["sha256"] = report_sha256
    if missing:
        return None, "unverifiable"
    normalized_dataset = _stable_evidence_projection(dataset)
    normalized_dataset["sha256"] = dataset_sha256
    normalized_data_hashes_projection = _stable_evidence_projection(data_hashes)
    for name, reference in normalized_data_hashes.items():
        normalized_data_hashes_projection[name] = reference
    projection = {
        "symbol": str(payload.get("symbol", "")).upper(),
        "target_session": str(payload.get("target_session", "")),
        "policy_version": str(payload.get("policy_version", "")),
        "reports": normalized_reports,
        "temporal_alignment": _stable_evidence_projection(alignment),
        "data_hashes": normalized_data_hashes_projection,
        "dataset": normalized_dataset,
        "coordination": _stable_evidence_projection(payload.get("coordination", {})),
    }
    return content_sha256(projection), "verified"


def _load(row: sqlite3.Row) -> dict[str, Any]:
    payload = json.loads(row["payload_json"])
    outcome = _latest_outcome(str(row["decision_id"]))
    if outcome is not None:
        payload["outcome"] = outcome
        payload["status"] = "evaluated"
        payload["evaluation_id"] = outcome.get("evaluation_id")
    else:
        payload.setdefault("outcome", None)
        payload.setdefault("evaluation_id", None)
    return payload


def _latest_outcome(decision_id: str) -> dict[str, Any] | None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT evaluation_id, evaluated_at_utc, outcome_json FROM coordination_outcomes "
            "WHERE decision_id = ? ORDER BY evaluated_at_utc DESC LIMIT 1",
            (decision_id,),
        ).fetchone()
    if not row:
        return None
    outcome = json.loads(row["outcome_json"])
    outcome["evaluation_id"] = row["evaluation_id"]
    outcome["evaluated_at_utc"] = row["evaluated_at_utc"]
    return outcome


def save_decision(payload: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    initialize()
    result = dict(payload)
    decision_id = str(result.get("decision_id") or "")
    if not decision_id:
        raise ValueError("La decisión coordinada requiere decision_id.")
    try:
        UUID(decision_id)
    except ValueError as exc:
        raise ValueError("decision_id debe ser un UUID válido.") from exc
    created = str(result.get("created_at_utc") or _now())
    result["created_at_utc"] = created
    digest = content_sha256({key: value for key, value in result.items() if key != "created_at_utc"})
    with _connection() as connection:
        existing = connection.execute(
            "SELECT * FROM coordination_decisions WHERE decision_id = ?", (decision_id,)
        ).fetchone()
        if existing:
            if str(existing["content_sha256"]) == digest:
                return _load(existing), False
            raise CoordinationConflictError("La decisión coordinada es inmutable y ya existe con otro contenido.")
        connection.execute(
            """INSERT INTO coordination_decisions
               (decision_id, created_at_utc, symbol, target_session, status,
                final_decision, policy_version, content_sha256, payload_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                decision_id,
                created,
                str(result.get("symbol", "")),
                str(result.get("target_session", "")),
                str(result.get("status", "pending")),
                str(result.get("final_decision", "NO_DECISION")),
                str(result.get("policy_version", "")),
                digest,
                _json(result),
            ),
        )
    return result, True


def save_operational_decision(payload: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Persist an operational decision without adopting ambiguous history."""

    initialize()
    result = dict(payload)
    decision_id = str(result.get("decision_id") or "")
    if not decision_id:
        raise ValueError("Operational decision requires decision_id.")
    try:
        UUID(decision_id)
    except ValueError as exc:
        raise ValueError("decision_id must be a valid UUID.") from exc
    symbol = str(result.get("symbol", "")).upper()
    target_session = str(result.get("target_session", ""))
    policy_version = str(result.get("policy_version", ""))
    created = str(result.get("created_at_utc") or _now())
    result["created_at_utc"] = created
    digest = content_sha256({key: value for key, value in result.items() if key != "created_at_utc"})
    evidence_sha, evidence_status = evidence_fingerprint(result)
    claimed_decision_id = decision_id
    inserted = False

    with _connection(immediate=True) as connection:
        claim = connection.execute(
            "SELECT decision_id, evidence_sha256, evidence_status "
            "FROM coordination_context_claims "
            "WHERE symbol = ? AND target_session = ? AND policy_version = ?",
            (symbol, target_session, policy_version),
        ).fetchone()
        if claim:
            claimed_decision_id = str(claim["decision_id"])
            existing = connection.execute(
                "SELECT 1 FROM coordination_decisions WHERE decision_id = ?",
                (claimed_decision_id,),
            ).fetchone()
            if existing is None:
                # A claim without its decision is an incomplete interrupted state.
                # Remove only the orphan claim inside the same transaction so a
                # later verified run can recover the context without deleting
                # any historical decision.
                connection.execute(
                    "DELETE FROM coordination_context_claims "
                    "WHERE symbol = ? AND target_session = ? AND policy_version = ?",
                    (symbol, target_session, policy_version),
                )
                claim = None
                claimed_decision_id = decision_id
            if claim:
                stored_evidence = str(claim["evidence_sha256"] or "")
                stored_status = str(claim["evidence_status"] or "")
                if stored_status != "verified" or not stored_evidence:
                    raise OperationalContextConflictError(
                        "Operational context provenance is not verifiable; explicit review is required."
                    )
                if evidence_status != "verified" or not evidence_sha:
                    raise OperationalContextConflictError(
                        "Current evidence provenance is insufficient to recover the operational context."
                    )
                if stored_evidence != evidence_sha:
                    raise OperationalContextConflictError(
                        "Operational evidence changed; review is required and no second decision was created."
                    )
        if not claim:
            existing = connection.execute(
                "SELECT * FROM coordination_decisions WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
            if existing:
                if str(existing["content_sha256"]) != digest:
                    raise CoordinationConflictError(
                        "The operational decision is immutable and has different content."
                    )
            else:
                connection.execute(
                    """INSERT INTO coordination_decisions
                       (decision_id, created_at_utc, symbol, target_session, status,
                        final_decision, policy_version, content_sha256, payload_json)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        decision_id,
                        created,
                        symbol,
                        target_session,
                        str(result.get("status", "pending")),
                        str(result.get("final_decision", "NO_DECISION")),
                        policy_version,
                        digest,
                        _json(result),
                    ),
                )
                inserted = True
            connection.execute(
                """INSERT INTO coordination_context_claims
                   (symbol, target_session, policy_version, decision_id, claimed_at_utc,
                    evidence_sha256, evidence_status)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    symbol,
                    target_session,
                    policy_version,
                    claimed_decision_id,
                    _now(),
                    evidence_sha,
                    evidence_status,
                ),
            )

    return get_decision(claimed_decision_id) or result, inserted


def get_decision(decision_id: str) -> dict[str, Any] | None:
    try:
        UUID(decision_id)
    except (ValueError, AttributeError):
        return None
    initialize()
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM coordination_decisions WHERE decision_id = ?", (decision_id,)
        ).fetchone()
    return _load(row) if row else None


def get_decision_for_context(symbol: str, target_session: str, policy_version: str) -> dict[str, Any] | None:
    """Return only a decision backed by an explicit operational claim."""

    initialize()
    with _connection() as connection:
        claim = connection.execute(
            "SELECT decision_id FROM coordination_context_claims "
            "WHERE symbol = ? AND target_session = ? AND policy_version = ?",
            (str(symbol).upper(), str(target_session), str(policy_version)),
        ).fetchone()
        if not claim:
            return None
        row = connection.execute(
            "SELECT * FROM coordination_decisions WHERE decision_id = ?",
            (claim["decision_id"],),
        ).fetchone()
    return _load(row) if row else None


def get_historical_decision_for_context(
    symbol: str, target_session: str, policy_version: str
) -> dict[str, Any] | None:
    """Read the earliest historical row without treating it as operational."""

    initialize()
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM coordination_decisions "
            "WHERE symbol = ? AND target_session = ? AND policy_version = ? "
            "ORDER BY created_at_utc ASC, decision_id ASC LIMIT 1",
            (str(symbol).upper(), str(target_session), str(policy_version)),
        ).fetchone()
    return _load(row) if row else None


def list_decisions(*, symbol: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 500))
    with _connection() as connection:
        if symbol:
            rows = connection.execute(
                "SELECT * FROM coordination_decisions WHERE symbol = ? "
                "ORDER BY created_at_utc DESC LIMIT ?", (symbol.upper(), safe_limit)
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT * FROM coordination_decisions ORDER BY created_at_utc DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
    return [_load(row) for row in rows]


def save_outcome(decision_id: str, outcome: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    initialize()
    decision = get_decision(decision_id)
    if decision is None:
        raise ValueError("Decisión coordinada no encontrada.")
    evaluation_id = str(outcome.get("evaluation_id") or "")
    if not evaluation_id:
        raise ValueError("La evaluación requiere evaluation_id.")
    try:
        UUID(evaluation_id)
    except ValueError as exc:
        raise ValueError("evaluation_id debe ser un UUID válido.") from exc
    evaluated_at = str(outcome.get("evaluated_at_utc") or _now())
    result = dict(outcome)
    result["evaluated_at_utc"] = evaluated_at
    digest = content_sha256(result)
    with _connection() as connection:
        existing = connection.execute(
            "SELECT * FROM coordination_outcomes WHERE evaluation_id = ?", (evaluation_id,)
        ).fetchone()
        if existing:
            if str(existing["content_sha256"]) == digest:
                return get_decision(decision_id) or decision, False
            raise CoordinationConflictError("La evaluación coordinada es inmutable.")
        existing_for_decision = connection.execute(
            "SELECT * FROM coordination_outcomes WHERE decision_id = ?", (decision_id,)
        ).fetchone()
        if existing_for_decision:
            if str(existing_for_decision["content_sha256"]) == digest:
                return get_decision(decision_id) or decision, False
            raise CoordinationConflictError("La decisión coordinada ya tiene un resultado inmutable.")
        connection.execute(
            """INSERT INTO coordination_outcomes
               (evaluation_id, decision_id, evaluated_at_utc, outcome_json, content_sha256)
               VALUES (?, ?, ?, ?, ?)""",
            (evaluation_id, decision_id, evaluated_at, _json(result), digest),
        )
    return get_decision(decision_id) or decision, True


def stats() -> dict[str, Any]:
    initialize()
    with _connection() as connection:
        decisions = int(connection.execute("SELECT COUNT(*) FROM coordination_decisions").fetchone()[0])
        outcomes = int(connection.execute("SELECT COUNT(*) FROM coordination_outcomes").fetchone()[0])
        pending = int(connection.execute(
            "SELECT COUNT(*) FROM coordination_decisions WHERE status = 'pending'"
        ).fetchone()[0])
    return {"decisions": decisions, "outcomes": outcomes, "pending": pending}


def save_cycle(payload: Mapping[str, Any]) -> tuple[dict[str, Any], bool]:
    """Persist one independent prospective-cycle observation append-only."""

    initialize()
    result = dict(payload)
    cycle_id = str(result.get("cycle_id") or "")
    if not cycle_id:
        raise ValueError("El ciclo multiagente requiere cycle_id.")
    started = str(result.get("started_at_utc") or _now())
    result["started_at_utc"] = started
    digest = content_sha256({key: value for key, value in result.items() if key != "completed_at_utc"})
    with _connection() as connection:
        existing = connection.execute(
            "SELECT * FROM coordination_cycles WHERE cycle_id = ?", (cycle_id,)
        ).fetchone()
        if existing:
            if str(existing["content_sha256"]) == digest:
                return _load_cycle(existing), False
            raise CoordinationConflictError("El ciclo multiagente es inmutable y ya existe con otro contenido.")
        connection.execute(
            """INSERT INTO coordination_cycles
               (cycle_id, started_at_utc, completed_at_utc, duration_seconds,
                status, latest_session, target_session, provider_json, news_json,
                policies_json, errors_json, result_json, content_sha256)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                cycle_id,
                started,
                result.get("completed_at_utc"),
                result.get("duration_seconds"),
                str(result.get("status", "unknown")),
                result.get("latest_session"),
                result.get("target_session"),
                _json(result.get("provider", {})),
                _json(result.get("news", {})),
                _json(result.get("policies", {})),
                _json(result.get("errors", [])),
                _json(result.get("result", {})),
                digest,
            ),
        )
    return result, True


def _load_cycle(row: sqlite3.Row) -> dict[str, Any]:
    return {
        "cycle_id": row["cycle_id"],
        "started_at_utc": row["started_at_utc"],
        "completed_at_utc": row["completed_at_utc"],
        "duration_seconds": row["duration_seconds"],
        "status": row["status"],
        "latest_session": row["latest_session"],
        "target_session": row["target_session"],
        "provider": json.loads(row["provider_json"]),
        "news": json.loads(row["news_json"]),
        "policies": json.loads(row["policies_json"]),
        "errors": json.loads(row["errors_json"]),
        "result": json.loads(row["result_json"]),
    }


def get_cycle(cycle_id: str) -> dict[str, Any] | None:
    initialize()
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM coordination_cycles WHERE cycle_id = ?", (cycle_id,)
        ).fetchone()
    return _load_cycle(row) if row else None


def list_cycles(*, limit: int = 20) -> list[dict[str, Any]]:
    initialize()
    safe_limit = max(1, min(int(limit), 100))
    with _connection() as connection:
        rows = connection.execute(
            "SELECT * FROM coordination_cycles ORDER BY started_at_utc DESC LIMIT ?",
            (safe_limit,),
        ).fetchall()
    return [_load_cycle(row) for row in rows]


def cycle_stats() -> dict[str, Any]:
    initialize()
    with _connection() as connection:
        total = int(connection.execute("SELECT COUNT(*) FROM coordination_cycles").fetchone()[0])
        completed = int(connection.execute(
            "SELECT COUNT(*) FROM coordination_cycles WHERE status = 'completed'"
        ).fetchone()[0])
        failures = int(connection.execute(
            "SELECT COUNT(*) FROM coordination_cycles WHERE status IN ('error', 'provider_error', 'skipped_locked')"
        ).fetchone()[0])
    return {"cycles": total, "completed": completed, "failures": failures}
