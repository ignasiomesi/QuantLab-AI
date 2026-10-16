from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

import main
import news_service
from news_analysis import analyze_text
from news_normalizer import NewsNormalizationError, normalize_item
from news_sources import get_source
from news_store import get_news, initialize, list_news, news_db_path, save_news
from news_temporal import assess_temporal_integrity


def raw_news(**overrides):
    record = {
        "external_id": "fixture-001",
        "title": "Apple reports strong quarterly revenue growth",
        "url": "https://example.test/story?id=1&utm_source=fixture",
        "summary": "The company reports results and announces a product update.",
        "published_at": "2024-01-02T14:30:00Z",
        "published_precision": "timestamp",
        "category": "earnings",
    }
    record.update(overrides)
    return record


def test_duplicate_urls_are_append_only_and_tracking_query_is_canonicalized(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_NEWS_DB", str(tmp_path / "news.sqlite3"))
    source = get_source("apple_newsroom")
    first = normalize_item(source, raw_news(), "2024-01-03T00:00:00Z")
    first["analysis"] = analyze_text(first["title"], first["summary"], source.default_symbol)
    first["related_symbols"] = first["analysis"]["symbols"]
    saved, inserted = save_news(first)
    duplicate, duplicate_inserted = save_news(first)

    assert inserted is True
    assert duplicate_inserted is False
    assert saved["url"] == "https://example.test/story?id=1"
    assert duplicate["news_id"] == saved["news_id"]
    assert len(list_news()) == 1


def test_missing_fields_are_rejected_without_persisting_incomplete_news():
    source = get_source("apple_newsroom")
    with pytest.raises(NewsNormalizationError, match="missing_title"):
        normalize_item(source, raw_news(title=""), "2024-01-03T00:00:00Z")
    with pytest.raises(NewsNormalizationError, match="url_invalid"):
        normalize_item(source, raw_news(url=None), "2024-01-03T00:00:00Z")


def test_temporal_integrity_separates_publication_and_first_observation():
    ordered = assess_temporal_integrity(
        "2024-01-02T14:30:00Z", "2024-01-03T00:00:00Z", published_precision="timestamp"
    )
    date_only = assess_temporal_integrity(
        "2024-01-02T00:00:00Z", "2024-01-03T00:00:00Z", published_precision="date"
    )
    invalid = assess_temporal_integrity(
        "2024-01-04T00:00:00Z", "2024-01-03T00:00:00Z", published_precision="timestamp"
    )
    missing = assess_temporal_integrity(None, "2024-01-03T00:00:00Z")

    assert ordered["status"] == "ordered_not_point_in_time_proven"
    assert ordered["point_in_time_safe"] is False
    assert date_only["status"] == "ordered_date_only_not_proven"
    assert invalid["publication_before_observation"] is False
    assert missing["status"] == "missing_publication_timestamp"


def test_experimental_analysis_is_explainable_and_not_predictive():
    result = analyze_text(
        "NVIDIA announces strong revenue growth",
        "The company expands its platform and reports a record quarter.",
        "NVDA",
    )
    assert result["experimental"] is True
    assert result["predictive"] is False
    assert "NVDA" in result["symbols"]
    assert "earnings" in result["topics"]
    assert result["sentiment"]["label"] == "POSITIVE"
    assert result["sentiment"]["evidence"]


def test_ingestion_handles_inaccessible_sources_without_fabricating_data(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_NEWS_DB", str(tmp_path / "news.sqlite3"))

    def unavailable(_key):
        raise RuntimeError("Fuente de noticias inaccesible: fixture")

    monkeypatch.setattr(news_service, "fetch_source", unavailable)
    result = news_service.ingest_news(["apple_newsroom"], observed_at="2024-01-03T00:00:00Z")

    assert result["inserted"] == 0
    assert result["items"] == []
    assert result["errors"][0]["source_key"] == "apple_newsroom"
    assert "fixture" in result["errors"][0]["error"]
    assert "API_KEY" not in result["errors"][0]["error"]


def test_ingestion_persists_fixture_and_can_be_read_after_reinitialization(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_NEWS_DB", str(tmp_path / "news.sqlite3"))

    monkeypatch.setattr(news_service, "fetch_source", lambda _key: [raw_news()])
    result = news_service.ingest_news(["apple_newsroom"], observed_at=datetime(2024, 1, 3, tzinfo=timezone.utc))
    initialize()

    assert result["inserted"] == 1
    persisted = list_news(symbol="AAPL")
    assert len(persisted) == 1
    assert get_news(persisted[0]["news_id"])["title"] == raw_news()["title"]
    assert persisted[0]["temporal"]["point_in_time_safe"] is False


def test_news_store_is_separate_from_prospective_ml_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_NEWS_DB", str(tmp_path / "news.sqlite3"))
    assert news_db_path() != tmp_path / "ml-evaluations.sqlite3"
    assert news_db_path().name == "news.sqlite3"


def test_news_api_catalog_and_ingestion_are_isolated_from_existing_agent_routes(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANTLAB_NEWS_DB", str(tmp_path / "news.sqlite3"))
    monkeypatch.setattr(news_service, "fetch_source", lambda _key: [raw_news()])
    client = TestClient(main.app)

    catalog = client.get("/api/news/sources")
    assert catalog.status_code == 200
    assert catalog.json()["point_in_time_safe"] is False
    assert {item["key"] for item in catalog.json()["sources"]} >= {"sec_aapl", "nvidia_press"}

    response = client.post(
        "/api/news/ingest",
        json={"sources": ["apple_newsroom"], "limit_per_source": 1},
    )
    assert response.status_code == 200
    assert response.json()["inserted"] == 1
    assert client.get("/api/news?symbol=AAPL").json()["news"]
    assert client.get("/api/health").json()["mode"] == "PAPER_ONLY"
