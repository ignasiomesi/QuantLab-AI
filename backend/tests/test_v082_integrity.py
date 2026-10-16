from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from uuid import uuid4

import pytest

from multiagent_coordinator_store import (
    OperationalContextConflictError,
    evidence_fingerprint,
    get_decision_for_context,
    get_historical_decision_for_context,
    initialize,
    save_decision,
    save_operational_decision,
    stats,
)
from scripts import run_prospective_cycle as prospective_cycle


VALID_QUANT_HASH = "1" * 64
VALID_NEWS_HASH = "2" * 64


def _model(model_id: str, symbol: str) -> dict[str, str]:
    return {
        "model_id": model_id,
        "model_version": "fixture-v1",
        "symbol": symbol,
        "role": "CHAMPION",
        "lifecycle": "ACTIVE",
        "registered_at_utc": "2026-10-01T00:00:00+00:00",
    }


def test_operational_runner_uses_manual_canonical_model_and_keeps_alternative_research_model(
    monkeypatch,
):
    inventory = [
        _model("aapl-alternative", "AAPL"),
        _model("aapl-canonical", "AAPL"),
        _model("msft-canonical", "MSFT"),
        _model("nvda-canonical", "NVDA"),
    ]
    monkeypatch.setattr(prospective_cycle, "list_model_versions", lambda **_kwargs: inventory)
    monkeypatch.setattr(
        prospective_cycle,
        "get_manual_model_selection",
        lambda symbol: {"model_id": "aapl-canonical"} if symbol == "AAPL" else None,
    )

    selected, skipped = prospective_cycle._operational_models(inventory)

    assert {item["model_id"] for item in selected} == {
        "aapl-canonical",
        "msft-canonical",
        "nvda-canonical",
    }
    alternative = next(item for item in skipped if item["model_id"] == "aapl-alternative")
    assert alternative["reason_code"] == "non_canonical_operational_model"


def test_operational_runner_blocks_ambiguous_symbol_without_manual_selection(monkeypatch):
    inventory = [_model("aapl-one", "AAPL"), _model("aapl-two", "AAPL")]
    monkeypatch.setattr(prospective_cycle, "list_model_versions", lambda **_kwargs: inventory)
    monkeypatch.setattr(prospective_cycle, "get_manual_model_selection", lambda _symbol: None)

    selected, skipped = prospective_cycle._operational_models(inventory)

    assert selected == []
    assert {item["model_id"] for item in skipped} == {"aapl-one", "aapl-two"}
    assert all(item["reason_code"] == "canonical_model_blocked" for item in skipped)


def _decision(
    *, decision_id: str, final_decision: str = "BUY", evidence_variant: str = "stable"
) -> dict[str, object]:
    return {
        "decision_id": decision_id,
        "symbol": "AAPL",
        "target_session": "2026-10-16",
        "status": "pending",
        "final_decision": final_decision,
        "policy_version": "conservative-context-v1",
        "reports": {
            "quantitative": {"dataset": {"sha256": VALID_QUANT_HASH}, "prediction": {"action": final_decision}},
            "news": {"dataset": {"sha256": VALID_NEWS_HASH}, "news_considered": [{"news_id": evidence_variant}]},
            "market": {"dataset": {"sha256": VALID_QUANT_HASH}, "regime": {"label": evidence_variant}},
        },
        "temporal_alignment": {"valid": True, "observation_session": "2026-10-15"},
        "data_hashes": {"quantitative": VALID_QUANT_HASH, "news": VALID_NEWS_HASH, "market": VALID_QUANT_HASH},
        "dataset": {"dataset_id": "fixture", "sha256": VALID_QUANT_HASH},
        "coordination": {"final_decision": final_decision, "evidence_variant": evidence_variant},
    }


def test_evidence_fingerprint_accepts_real_sha256_and_normalizes_case():
    payload = _decision(decision_id=str(uuid4()))
    payload["dataset"]["sha256"] = "A" * 64
    payload["reports"]["quantitative"]["dataset"]["sha256"] = "B" * 64
    payload["reports"]["news"]["dataset"]["sha256"] = "C" * 64
    payload["reports"]["market"]["dataset"]["sha256"] = "D" * 64
    payload["data_hashes"] = {
        "quantitative": "B" * 64,
        "news": "C" * 64,
        "market": "D" * 64,
    }

    fingerprint, status = evidence_fingerprint(payload)

    assert status == "verified"
    assert fingerprint is not None
    lower_payload = _decision(decision_id=str(uuid4()))
    lower_payload["dataset"]["sha256"] = "a" * 64
    lower_payload["reports"]["quantitative"]["dataset"]["sha256"] = "b" * 64
    lower_payload["reports"]["news"]["dataset"]["sha256"] = "c" * 64
    lower_payload["reports"]["market"]["dataset"]["sha256"] = "d" * 64
    lower_payload["data_hashes"] = {
        "quantitative": "b" * 64,
        "news": "c" * 64,
        "market": "d" * 64,
    }
    assert evidence_fingerprint(lower_payload) == (fingerprint, "verified")


@pytest.mark.parametrize(
    ("field", "value"),
    [
        (("dataset", "sha256"), ""),
        (("dataset", "sha256"), "a" * 63),
        (("dataset", "sha256"), "g" * 64),
        (("data_hashes", "news"), "not-a-sha256"),
        (("reports", "market", "dataset", "sha256"), "f" * 65),
    ],
)
def test_evidence_fingerprint_rejects_empty_short_non_hex_and_malformed_hashes(field, value):
    payload = _decision(decision_id=str(uuid4()))
    target = payload
    for key in field[:-1]:
        target = target[key]
    target[field[-1]] = value

    assert evidence_fingerprint(payload) == (None, "unverifiable")


def test_dataset_id_is_not_treated_as_a_sha256_hash():
    payload = _decision(decision_id=str(uuid4()))
    payload["dataset"] = {"dataset_id": "a" * 64}

    assert evidence_fingerprint(payload) == (None, "unverifiable")


def test_operational_context_is_idempotent_without_overwriting_history(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "coordinator.sqlite3"))
    first_id = str(uuid4())
    second_id = str(uuid4())

    first, inserted = save_operational_decision(_decision(decision_id=first_id))
    recovered, recovered_inserted = save_operational_decision(
        _decision(decision_id=second_id)
    )

    assert inserted is True
    assert recovered_inserted is False
    assert recovered["decision_id"] == first["decision_id"]
    assert stats()["decisions"] == 1
    assert get_decision_for_context("AAPL", "2026-10-16", "conservative-context-v1")["decision_id"] == first_id


def test_changed_evidence_requires_review_and_never_creates_a_second_operational_decision(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "coordinator.sqlite3"))
    save_operational_decision(_decision(decision_id=str(uuid4())))

    with pytest.raises(OperationalContextConflictError, match="evidence changed"):
        save_operational_decision(_decision(decision_id=str(uuid4()), evidence_variant="changed"))

    assert stats()["decisions"] == 1


def test_historical_no_decision_does_not_block_a_verified_operational_decision(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "coordinator.sqlite3"))
    historical_id = str(uuid4())
    save_decision({
        "decision_id": historical_id,
        "symbol": "AAPL",
        "target_session": "2026-10-16",
        "status": "pending",
        "final_decision": "NO_DECISION",
        "policy_version": "conservative-context-v1",
    })

    operational, inserted = save_operational_decision(_decision(decision_id=str(uuid4())))

    assert inserted is True
    assert operational["decision_id"] != historical_id
    assert get_decision_for_context("AAPL", "2026-10-16", "conservative-context-v1")["decision_id"] == operational["decision_id"]
    assert get_historical_decision_for_context("AAPL", "2026-10-16", "conservative-context-v1")["decision_id"] == historical_id


def test_orphan_operational_claim_is_recoverable_without_blocking_context(tmp_path, monkeypatch):
    db_path = tmp_path / "coordinator.sqlite3"
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(db_path))
    initialize()
    orphan_id = str(uuid4())
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """INSERT INTO coordination_context_claims
               (symbol, target_session, policy_version, decision_id, claimed_at_utc,
                evidence_sha256, evidence_status)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                "AAPL",
                "2026-10-16",
                "conservative-context-v1",
                orphan_id,
                "2026-10-15T22:30:00+00:00",
                "fixture-evidence",
                "verified",
            ),
        )

    recovered, inserted = save_operational_decision(_decision(decision_id=str(uuid4())))

    assert inserted is True
    assert recovered["decision_id"] != orphan_id
    assert stats()["decisions"] == 1
    with sqlite3.connect(db_path) as connection:
        claim = connection.execute(
            "SELECT decision_id FROM coordination_context_claims "
            "WHERE symbol = ? AND target_session = ? AND policy_version = ?",
            ("AAPL", "2026-10-16", "conservative-context-v1"),
        ).fetchone()
    assert claim[0] == recovered["decision_id"]


def test_unverifiable_evidence_is_explicitly_not_recovered(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "coordinator.sqlite3"))
    incomplete = {"decision_id": str(uuid4()), "symbol": "AAPL", "target_session": "2026-10-16", "policy_version": "conservative-context-v1"}
    save_operational_decision(incomplete)

    with pytest.raises(OperationalContextConflictError, match="provenance"):
        save_operational_decision({**incomplete, "decision_id": str(uuid4())})

    assert stats()["decisions"] == 1


def test_operational_context_is_atomic_under_concurrent_retries(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "coordinator.sqlite3"))

    def write(index: int):
        return save_operational_decision(
            _decision(decision_id=str(uuid4()), final_decision="BUY")
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(write, range(12)))

    assert len({item[0]["decision_id"] for item in results}) == 1
    assert sum(1 for _, inserted in results if inserted) == 1
    assert stats()["decisions"] == 1


def test_transaction_rolls_back_decision_and_claim_when_claim_insert_fails(tmp_path, monkeypatch):
    db_path = tmp_path / "coordinator.sqlite3"
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(db_path))
    initialize()
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """CREATE TRIGGER fail_context_claim AFTER INSERT ON coordination_context_claims
               BEGIN SELECT RAISE(ABORT, 'fixture claim failure'); END;"""
        )

    with pytest.raises(sqlite3.IntegrityError, match="fixture claim failure"):
        save_operational_decision(_decision(decision_id=str(uuid4())))
    assert stats()["decisions"] == 0
    assert get_decision_for_context("AAPL", "2026-10-16", "conservative-context-v1") is None

    with sqlite3.connect(db_path) as connection:
        connection.execute("DROP TRIGGER fail_context_claim")
    recovered, inserted = save_operational_decision(_decision(decision_id=str(uuid4())))
    assert inserted is True
    assert recovered["decision_id"]


def test_existing_schema_migration_is_additive_and_idempotent(tmp_path, monkeypatch):
    db_path = tmp_path / "legacy.sqlite3"
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(db_path))
    historical_id = str(uuid4())
    with sqlite3.connect(db_path) as connection:
        connection.executescript(
            """
            CREATE TABLE coordination_decisions (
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
            CREATE TABLE coordination_context_claims (
                symbol TEXT NOT NULL,
                target_session TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                decision_id TEXT NOT NULL,
                claimed_at_utc TEXT NOT NULL,
                PRIMARY KEY(symbol, target_session, policy_version)
            );
            INSERT INTO coordination_decisions VALUES (
                '""" + historical_id + """', '2026-10-15T00:00:00+00:00', 'AAPL',
                '2026-10-16', 'pending', 'NO_DECISION', 'conservative-context-v1', 'legacy', '{}'
            );
            """
        )

    initialize()
    initialize()
    with sqlite3.connect(db_path) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(coordination_context_claims)")}
        preserved = connection.execute("SELECT final_decision FROM coordination_decisions WHERE decision_id = ?", (historical_id,)).fetchone()
        claims = connection.execute("SELECT COUNT(*) FROM coordination_context_claims").fetchone()[0]
    assert {"evidence_sha256", "evidence_status"}.issubset(columns)
    assert preserved[0] == "NO_DECISION"
    assert claims == 0


def test_multiprocess_retries_have_one_operational_decision(tmp_path, monkeypatch):
    db_path = tmp_path / "multiprocess.sqlite3"
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(db_path))
    backend_root = Path(__file__).resolve().parents[1]
    payload = _decision(decision_id="00000000-0000-0000-0000-000000000000")
    code = (
        "import json, uuid; "
        "from multiagent_coordinator_store import save_operational_decision; "
        "payload=json.loads(" + repr(json.dumps(payload)) + "); "
        "payload['decision_id']=str(uuid.uuid4()); "
        "saved, inserted=save_operational_decision(payload); "
        "print(json.dumps({'decision_id':saved['decision_id'],'inserted':inserted}))"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(backend_root) + os.pathsep + environment.get("PYTHONPATH", "")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"

    def run_child(_index: int):
        return subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(backend_root),
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        children = list(pool.map(run_child, range(8)))
    assert all(child.returncode == 0 for child in children), [child.stderr for child in children]
    results = [json.loads(child.stdout) for child in children]
    assert len({item["decision_id"] for item in results}) == 1
    assert sum(1 for item in results if item["inserted"]) == 1
    assert stats()["decisions"] == 1
