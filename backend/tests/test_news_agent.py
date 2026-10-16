from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import main
from news_agent import NewsAgentUnavailable, agent_status, build_news_analysis, get_text_model
from news_agent_service import run_news_agent
from news_agent_store import get_analysis, list_analyses, save_outcome
from news_analysis import analyze_text
from news_normalizer import normalize_item
from news_sources import get_source
from news_store import list_news, save_news


def _save_fixture(monkeypatch, tmp_path, *, observed: str = "2026-10-13T15:00:00Z", **overrides):
    monkeypatch.setenv("QUANTLAB_NEWS_DB", str(tmp_path / "news.sqlite3"))
    raw = {
        "external_id": "fixture-news-1",
        "title": "Apple reports strong quarterly revenue growth",
        "url": "https://example.test/news?id=1",
        "summary": "Apple announces a product update and record results.",
        "published_at": "2026-10-13T14:00:00Z",
        "published_precision": "timestamp",
        "category": "earnings",
    }
    raw.update(overrides)
    source = get_source("apple_newsroom")
    record = normalize_item(source, raw, observed)
    record["analysis"] = analyze_text(record["title"], record["summary"], source.default_symbol)
    record["related_symbols"] = record["analysis"]["symbols"]
    return save_news(record)[0]


def test_news_agent_classifies_company_event_and_sentiment(monkeypatch, tmp_path):
    item = _save_fixture(monkeypatch, tmp_path)
    result = run_news_agent(
        symbol="AAPL",
        agent="heuristic",
        decision_timestamp_utc="2026-10-13T16:00:00Z",
        mode="prospective",
        max_age_hours=24,
    )

    assert result["implementation"] == "heuristic"
    assert result["sentiment"]["label"] == "POSITIVE"
    assert "earnings" in result["events"]
    assert "AAPL" in result["companies"]
    assert result["data_used"]["news_ids"] == [item["news_id"]]
    assert result["predictive"] is False
    assert result["trading_recommendation"] is None


def test_real_nlp_adapter_contract_is_tested_without_downloading_a_model(monkeypatch, tmp_path):
    item = _save_fixture(monkeypatch, tmp_path)

    class FakeLocalNLP:
        agent_id = "news-finbert"
        model_version = "local-fixture-sha256"
        implementation = "real_nlp"

        def sentiment(self, _text):
            return {"label": "POSITIVE", "raw_score": 0.91, "evidence": ["fixture-model"], "calibrated": False}

    result = build_news_analysis(
        [item],
        symbol="AAPL",
        decision_at=datetime(2026, 10, 13, 16, tzinfo=timezone.utc),
        model=FakeLocalNLP(),
        mode="prospective",
        max_age_hours=24,
        analyzed_at=datetime(2026, 10, 13, 16, 1, tzinfo=timezone.utc),
    )
    assert result["implementation"] == "real_nlp"
    assert result["model_version"] == "local-fixture-sha256"
    assert result["sentiment"]["label"] == "POSITIVE"
    assert result["confidence_status"] == "not_a_calibrated_probability"


def test_installed_model_runs_real_cpu_inference_reproducibly():
    status = agent_status()["finbert"]
    if not status["available"]:
        pytest.skip("No hay un artefacto NLP local instalado en este entorno.")
    model = get_text_model("finbert")
    first = model.sentiment("The company reported strong quarterly earnings and raised its outlook.")
    second = model.sentiment("The company reported strong quarterly earnings and raised its outlook.")
    assert model.implementation == "real_nlp"
    assert first["label"] in {"POSITIVE", "NEGATIVE", "NEUTRAL"}
    assert first["raw_score"] is not None
    assert first["label"] == second["label"]
    assert first["raw_score"] == second["raw_score"]


def test_future_news_is_excluded_from_analysis(monkeypatch, tmp_path):
    _save_fixture(monkeypatch, tmp_path, observed="2026-10-13T16:00:00Z")
    result = run_news_agent(symbol="AAPL", agent="heuristic", decision_timestamp_utc="2026-10-13T15:00:00Z")

    assert result["abstained"] is True
    assert result["data_used"]["news_count"] == 0
    assert result["temporal_integrity"]["status"] == "no_eligible_news"


def test_stale_news_abstains_in_prospective_mode(monkeypatch, tmp_path):
    _save_fixture(monkeypatch, tmp_path, observed="2026-10-10T14:00:00Z", published_at="2026-10-10T13:00:00Z")
    result = run_news_agent(
        symbol="AAPL",
        agent="heuristic",
        decision_timestamp_utc="2026-10-13T15:00:00Z",
        max_age_hours=24,
    )
    assert result["abstained"] is True
    assert "ventana temporal" in result["abstention_reason"]


def test_insufficient_text_abstains_without_inventing_sentiment(monkeypatch, tmp_path):
    _save_fixture(monkeypatch, tmp_path, title="Apple", summary="", category="filing")
    result = run_news_agent(symbol="AAPL", agent="heuristic", decision_timestamp_utc="2026-10-13T16:00:00Z")
    assert result["sentiment"]["label"] in {"ABSTAIN", "INSUFFICIENT_EVIDENCE"}
    assert result["abstained"] is True
    assert result["uncertainty"] == "HIGH"


def test_duplicate_analysis_is_idempotent_and_persistent(monkeypatch, tmp_path):
    _save_fixture(monkeypatch, tmp_path)
    first = run_news_agent(symbol="AAPL", agent="heuristic", decision_timestamp_utc="2026-10-13T16:00:00Z", max_age_hours=24)
    second = run_news_agent(symbol="AAPL", agent="heuristic", decision_timestamp_utc="2026-10-13T16:00:00Z", max_age_hours=24)

    assert first["analysis_id"] == second["analysis_id"]
    assert len(list_analyses(symbol="AAPL")) == 1
    persisted = get_analysis(first["analysis_id"])
    assert persisted is not None
    assert persisted["agent_id"] == "news-heuristic"
    assert len(list_news(symbol="AAPL")) == 1


def test_finbert_never_downloads_and_reports_missing_local_artifact(monkeypatch, tmp_path):
    monkeypatch.setenv("QUANTLAB_NLP_MODEL_PATH", str(tmp_path / "missing-model"))
    with pytest.raises(NewsAgentUnavailable, match="directorio local existente"):
        get_text_model("finbert")
    assert get_text_model("auto").implementation == "heuristic"


def test_research_analysis_can_use_old_news_but_keeps_temporal_warning(monkeypatch, tmp_path):
    _save_fixture(monkeypatch, tmp_path, observed="2024-01-03T00:00:00Z", published_at="2024-01-02T14:00:00Z")
    result = run_news_agent(
        symbol="AAPL",
        agent="heuristic",
        mode="research",
        decision_timestamp_utc="2026-10-13T16:00:00Z",
        max_age_hours=7200,
    )
    assert result["data_used"]["news_count"] == 1
    assert result["temporal_integrity"]["point_in_time_safe"] is False
    assert result["mode"] == "research"


def test_later_outcome_requires_a_later_observation_and_is_append_only(monkeypatch, tmp_path):
    _save_fixture(monkeypatch, tmp_path)
    result = run_news_agent(symbol="AAPL", agent="heuristic", decision_timestamp_utc="2026-10-13T16:00:00Z")
    with pytest.raises(ValueError, match="después"):
        save_outcome(result["analysis_id"], {"observed_at_utc": "2026-10-13T15:00:00Z", "label": "not_evaluated"})
    updated = save_outcome(result["analysis_id"], {"observed_at_utc": "2026-10-14T16:00:00Z", "label": "descriptive_only"})
    assert updated["outcome"]["label"] == "descriptive_only"


def test_news_agent_api_isolated_from_first_agent(monkeypatch, tmp_path):
    _save_fixture(monkeypatch, tmp_path)
    client = TestClient(main.app)
    before = client.get("/api/health").json()
    status = client.get("/api/news-agent/status")
    response = client.post(
        "/api/news-agent/analyze",
        json={"symbol": "AAPL", "agent": "heuristic", "decision_timestamp_utc": "2026-10-13T16:00:00Z"},
    )
    after = client.get("/api/health").json()
    assert status.status_code == 200
    assert response.status_code == 200
    assert response.json()["analysis"]["agent_id"] == "news-heuristic"
    assert before == after == {"ok": True, "mode": "PAPER_ONLY", "data_source": main.SOURCE}
