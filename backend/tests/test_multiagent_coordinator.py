from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from contextlib import nullcontext
from types import SimpleNamespace
from uuid import uuid4

import pytest

from multiagent_coordinator import (
    PARTIAL_CONTEXT_POLICY_VERSION,
    align_temporal_context,
    coordinate_reports,
    decision_id_for,
)
from multiagent_coordinator_store import (
    CoordinationConflictError,
    get_decision,
    get_decision_for_context,
    get_historical_decision_for_context,
    list_cycles,
    save_cycle,
    save_decision,
    save_outcome,
    stats,
)
from multiagent_coordinator import _news_availability
import multiagent_prospective as prospective_runner
import multiagent_coordinator_service as coordinator_service


FIXTURE_QUANT_HASH = "1" * 64
FIXTURE_NEWS_HASH = "2" * 64


def _dataset():
    return SimpleNamespace(
        metadata={
            "dataset_id": "fixture-coordinator",
            "dataset_version": "fixture-1",
            "sha256": FIXTURE_QUANT_HASH,
            "provider": "fixture-only",
            "point_in_time_safe": False,
            "point_in_time_warning": "Fixture; no demuestra point-in-time.",
        },
        rows=[{"date": "2026-01-02"}, {"date": "2026-01-05"}],
    )


def _reports(*, news_label="POSITIVE", news_first="2026-01-05T20:00:00+00:00"):
    return {
        "quantitative": {
            "agent_id": "quantitative-ml", "symbol": "AAPL",
            "decision_timestamp_utc": "2026-01-05T23:59:59+00:00",
            "observed_through": "2026-01-05", "abstained": False,
            "dataset": {"sha256": FIXTURE_QUANT_HASH},
            "prediction": {"action": "BUY", "probabilities": {"BUY": 0.8, "SELL": 0.1, "HOLD": 0.1}},
            "temporal_integrity": {"future_data_used": False, "features_observed_through": "2026-01-05"},
        },
        "news": {
            "agent_id": "news-finbert", "symbol": "AAPL",
            "decision_timestamp_utc": "2026-01-05T23:59:59+00:00", "abstained": False,
            "sentiment": {"label": news_label},
            "news_considered": [{"news_id": "n1", "first_observed_at_utc": news_first, "published_at_utc": "2026-01-05T18:00:00+00:00"}],
            "dataset": {"sha256": FIXTURE_NEWS_HASH},
            "temporal_integrity": {"future_data_used": False},
        },
        "market": {
            "agent_id": "market-regime", "symbol": "AAPL",
            "decision_timestamp_utc": "2026-01-05T23:59:59+00:00", "observed_session": "2026-01-05", "abstained": False,
            "uncertainty": "LOW", "regime": {"label": "REGIME_0"},
            "dataset": {"sha256": FIXTURE_QUANT_HASH},
            "temporal_integrity": {"future_data_used": False, "features_observed_through": "2026-01-05"},
        },
    }


def _alignment(reports):
    return align_temporal_context(
        reports=reports,
        cutoff_utc=datetime(2026, 1, 5, 23, 59, 59, tzinfo=timezone.utc),
        observation_session=date(2026, 1, 5),
        target_session=date(2026, 1, 6),
        dataset=_dataset(),
        symbol="AAPL",
    )


def test_temporal_alignment_uses_first_observed_and_rejects_future_news():
    reports = _reports(news_first="2026-01-06T00:00:01+00:00")
    result = _alignment(reports)
    assert result["valid"] is False
    assert any("conocida después" in reason for reason in result["reasons"])


def test_conservative_policy_passes_aligned_direction_through_risk():
    reports = _reports()
    result = coordinate_reports(
        symbol="AAPL", reports=reports, alignment=_alignment(reports),
        cash=Decimal("15"), held_quantity=Decimal("0"), fee=Decimal("0.02"),
    )
    assert result["mode"] == "PAPER_COORDINATION"
    assert result["proposed_action"] == "BUY"
    assert result["final_decision"] == "BUY"
    assert result["constraints"]["orders_submitted"] is False


@pytest.mark.parametrize("label", ["ABSTAIN", "INSUFFICIENT_EVIDENCE", "AMBIGUOUS"])
def test_insufficient_or_ambiguous_context_abstains(label):
    reports = _reports(news_label=label)
    result = coordinate_reports(symbol="AAPL", reports=reports, alignment=_alignment(reports))
    assert result["final_decision"] == "NO_DECISION"
    assert result["decision_type"] == "ABSTAIN"
    assert result["abstained"] is True


def test_risk_policy_keeps_sell_without_position_as_hold():
    reports = _reports()
    reports["quantitative"]["prediction"] = {"action": "SELL", "probabilities": {"BUY": 0.1, "SELL": 0.8, "HOLD": 0.1}}
    reports["news"]["sentiment"]["label"] = "NEGATIVE"
    result = coordinate_reports(symbol="AAPL", reports=reports, alignment=_alignment(reports), held_quantity=Decimal("0"))
    assert result["proposed_action"] == "SELL"
    assert result["final_decision"] == "HOLD"
    assert "posición" in result["explanation"][-1]

    agnostic = coordinate_reports(symbol="AAPL", reports=reports, alignment=_alignment(reports))
    assert agnostic["proposed_action"] == "SELL"
    assert agnostic["final_decision"] == "SELL"


def test_decision_id_is_reproducible_and_store_is_append_only(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "multiagent.sqlite3"))
    reports = _reports()
    alignment = _alignment(reports)
    coordination = coordinate_reports(symbol="AAPL", reports=reports, alignment=alignment)
    decision_id = decision_id_for(symbol="AAPL", target_session=date(2026, 1, 6), reports=reports, alignment=alignment, coordination=coordination)
    assert decision_id == decision_id_for(symbol="AAPL", target_session=date(2026, 1, 6), reports=reports, alignment=alignment, coordination=coordination)
    payload = {"decision_id": decision_id, "symbol": "AAPL", "target_session": "2026-01-06", "status": "pending", "final_decision": "BUY", "policy_version": "conservative-context-v1"}
    first, inserted = save_decision(payload)
    second, inserted_again = save_decision(payload)
    assert inserted is True
    assert inserted_again is False
    assert first["decision_id"] == second["decision_id"]
    assert get_decision(decision_id) is not None
    assert stats()["decisions"] == 1
    evaluated, outcome_inserted = save_outcome(decision_id, {
        "evaluation_id": str(uuid4()), "evaluated_at_utc": "2026-01-07T00:00:00+00:00", "label": "HOLD"
    })
    assert outcome_inserted is True
    assert evaluated["status"] == "evaluated"
    assert evaluated["outcome"]["label"] == "HOLD"
    with pytest.raises(CoordinationConflictError):
        save_decision({**payload, "final_decision": "SELL"})


def test_logical_context_reuses_first_decision_without_deleting_history(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "multiagent.sqlite3"))
    first_id = str(uuid4())
    second_id = str(uuid4())
    first, _ = save_decision({
        "decision_id": first_id, "symbol": "AAPL", "target_session": "2026-01-06",
        "status": "pending", "final_decision": "BUY", "policy_version": "conservative-context-v1",
    })
    save_decision({
        "decision_id": second_id, "symbol": "AAPL", "target_session": "2026-01-06",
        "status": "pending", "final_decision": "HOLD", "policy_version": "conservative-context-v1",
    })
    assert get_decision_for_context("AAPL", "2026-01-06", "conservative-context-v1") is None
    historical = get_historical_decision_for_context("AAPL", "2026-01-06", "conservative-context-v1")
    assert historical["decision_id"] == first["decision_id"]
    assert stats()["decisions"] == 2


def test_coordinated_analysis_does_not_adopt_historical_context_as_operational(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "multiagent.sqlite3"))
    monkeypatch.setattr(coordinator_service, "load_temporal_dataset", lambda: _dataset())
    monkeypatch.setattr(coordinator_service, "prospective_context", lambda _dataset, observation_date=None: SimpleNamespace(
        observation_date=date(2026, 1, 5), target_date=date(2026, 1, 6)
    ))
    reports = _reports()
    monkeypatch.setattr(coordinator_service, "build_quantitative_report", lambda **_kwargs: reports["quantitative"])
    monkeypatch.setattr(coordinator_service, "build_news_report", lambda **_kwargs: reports["news"])
    monkeypatch.setattr(coordinator_service, "build_market_report", lambda **_kwargs: reports["market"])
    monkeypatch.setattr(coordinator_service, "save_analysis", lambda _report: None)
    existing_id = str(uuid4())
    save_decision({
        "decision_id": existing_id, "symbol": "AAPL", "target_session": "2026-01-06",
        "status": "pending", "final_decision": "BUY", "policy_version": "conservative-context-v1",
    })
    result = coordinator_service.run_coordinated_analysis(
        symbol="AAPL", observation_date="2026-01-05", target_session="2026-01-06",
        cutoff_utc="2026-01-05T23:59:00+00:00",
    )
    assert result["decision_id"] != existing_id
    assert result["persisted_new"] is True
    assert stats()["decisions"] == 2

    repeated = coordinator_service.run_coordinated_analysis(
        symbol="AAPL", observation_date="2026-01-05", target_session="2026-01-06",
        cutoff_utc="2026-01-05T23:59:00+00:00",
    )
    assert repeated["decision_id"] == result["decision_id"]
    assert repeated["idempotent_recovered"] is True
    assert stats()["decisions"] == 2


def test_temporal_alignment_rejects_dataset_mismatch():
    reports = _reports()
    reports["market"]["dataset"]["sha256"] = "other-sha"
    result = _alignment(reports)
    assert result["valid"] is False
    assert any("hash" in reason for reason in result["reasons"])


def test_partial_policy_records_missing_news_without_inventing_direction():
    reports = _reports()
    reports["news"]["abstained"] = True
    reports["news"]["sentiment"] = {"label": "ABSTAIN"}
    result = coordinate_reports(
        symbol="AAPL", reports=reports, alignment=_alignment(reports),
        policy_version=PARTIAL_CONTEXT_POLICY_VERSION,
    )
    assert result["policy_version"] == PARTIAL_CONTEXT_POLICY_VERSION
    assert result["final_decision"] == "BUY"
    assert result["decision_type"] == "BUY"
    assert result["missing_agents"] == ["news"]
    assert "news" not in result["evidence_agents"]


def test_partial_policy_abstains_on_available_contradictory_news():
    reports = _reports(news_label="NEGATIVE")
    result = coordinate_reports(
        symbol="AAPL", reports=reports, alignment=_alignment(reports),
        policy_version=PARTIAL_CONTEXT_POLICY_VERSION,
    )
    assert result["final_decision"] == "NO_DECISION"
    assert result["decision_type"] == "ABSTAIN"
    assert "contradice" in result["abstention_reason"]


def test_news_availability_classifies_future_and_stale_records(monkeypatch):
    monkeypatch.setattr(
        "multiagent_coordinator.list_news",
        lambda limit=100: [
            {"news_id": "future", "related_symbols": ["AAPL"], "published_at_utc": "2026-01-05T18:00:00+00:00", "first_observed_at_utc": "2026-01-06T00:00:00+00:00", "temporal_status": "ordered_not_point_in_time_proven"},
            {"news_id": "stale", "related_symbols": ["AAPL"], "published_at_utc": "2025-12-01T18:00:00+00:00", "first_observed_at_utc": "2025-12-01T19:00:00+00:00", "temporal_status": "ordered_not_point_in_time_proven"},
            {"news_id": "valid", "related_symbols": ["AAPL"], "published_at_utc": "2026-01-05T18:00:00+00:00", "first_observed_at_utc": "2026-01-05T19:00:00+00:00", "temporal_status": "ordered_not_point_in_time_proven"},
        ],
    )
    result = _news_availability(
        symbol="AAPL",
        cutoff_utc=datetime(2026, 1, 5, 23, 59, tzinfo=timezone.utc),
        max_age_hours=48,
    )
    assert result["valid_count"] == 1
    assert result["discard_reasons"] == {"observed_after_cutoff": 1, "stale_for_prospective_window": 1}


def test_cycle_store_is_append_only_and_persists_after_reinitialization(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "multiagent.sqlite3"))
    payload = {
        "cycle_id": str(uuid4()), "started_at_utc": "2026-01-05T23:59:00+00:00",
        "completed_at_utc": "2026-01-05T23:59:01+00:00", "duration_seconds": 1.0,
        "status": "completed", "latest_session": "2026-01-05", "target_session": "2026-01-06",
        "provider": {"provider_ready": True}, "news": {"inserted": 1},
        "policies": {"conservative-context-v1": {"frequencies": {"NO_DECISION": 1}}},
        "errors": [], "result": {"decision_ids": []},
    }
    first, inserted = save_cycle(payload)
    second, inserted_again = save_cycle(payload)
    assert inserted is True
    assert inserted_again is False
    assert first["cycle_id"] == second["cycle_id"]
    assert len(list_cycles()) == 1


def test_decision_id_ignores_repeated_query_timestamps_but_keeps_policy():
    reports = _reports()
    alignment = _alignment(reports)
    first = coordinate_reports(symbol="AAPL", reports=reports, alignment=alignment)
    later_reports = _reports()
    later_reports["quantitative"]["decision_timestamp_utc"] = "2026-01-06T00:05:00+00:00"
    later_reports["news"]["decision_timestamp_utc"] = "2026-01-06T00:05:00+00:00"
    later_alignment = dict(alignment)
    later_alignment["cutoff_utc"] = "2026-01-06T00:05:00+00:00"
    later = coordinate_reports(symbol="AAPL", reports=later_reports, alignment=later_alignment)
    assert decision_id_for(symbol="AAPL", target_session=date(2026, 1, 6), reports=reports, alignment=alignment, coordination=first) == decision_id_for(
        symbol="AAPL", target_session=date(2026, 1, 6), reports=later_reports, alignment=later_alignment, coordination=later
    )
    partial = coordinate_reports(symbol="AAPL", reports=reports, alignment=alignment, policy_version=PARTIAL_CONTEXT_POLICY_VERSION)
    assert decision_id_for(symbol="AAPL", target_session=date(2026, 1, 6), reports=reports, alignment=alignment, coordination=first) != decision_id_for(
        symbol="AAPL", target_session=date(2026, 1, 6), reports=reports, alignment=alignment, coordination=partial
    )


def test_independent_cycle_orders_provider_news_and_both_policies(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_COORDINATOR_DB", str(tmp_path / "multiagent.sqlite3"))
    events = []
    dataset = SimpleNamespace(rows=[{"date": "2026-01-05"}], metadata={"dataset_id": "fixture", "sha256": "sha"})
    monkeypatch.setattr(prospective_runner, "process_lock", lambda: nullcontext())
    monkeypatch.setattr(prospective_runner, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setattr(prospective_runner, "current_new_york_datetime", lambda: datetime(2026, 1, 6, 18, tzinfo=timezone.utc))
    monkeypatch.setattr(prospective_runner, "prospective_context", lambda _dataset: SimpleNamespace(
        observation_date=date(2026, 1, 5), target_date=date(2026, 1, 6)
    ))

    def probe(latest, now_local):
        events.append("provider")
        return {"provider_ready": True, "new_session_available": False, "provider_latest_date": latest.isoformat()}

    def refresh(_probe, _current, _env):
        events.append("refresh")

    monkeypatch.setattr(prospective_runner, "_provider_helpers", lambda: (probe, refresh))
    monkeypatch.setattr(prospective_runner, "ingest_news", lambda **_kwargs: (events.append("news") or {"inserted": 1, "duplicates": 0, "skipped": 0, "source_results": [], "errors": [], "stats": {}, "limitations": []}))

    def run_for_symbols(**kwargs):
        events.append(kwargs["policy_version"])
        return {
            "decisions": [{
                "decision_id": str(uuid4()), "symbol": "AAPL", "status": "pending",
                "final_decision": "NO_DECISION", "decision_type": "ABSTAIN", "coordination": {"abstention_reason": "fixture", "missing_agents": []},
            }],
            "errors": [],
        }

    monkeypatch.setattr(prospective_runner, "run_for_symbols", run_for_symbols)
    result = prospective_runner.run_multiagent_prospective_cycle()
    assert result["status"] == "completed"
    assert events == ["provider", "refresh", "news", "conservative-context-v1", "partial-context-v1"]
    assert result["policies"]["conservative-context-v1"]["abstentions"] == 1
    assert len(list_cycles()) == 1
