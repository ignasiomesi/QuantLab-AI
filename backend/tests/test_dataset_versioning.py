from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
import json
from pathlib import Path

from scripts.import_ohlc_point_in_time import _write_package
from temporal_data import load_temporal_dataset


def _business_days(start: date, count: int) -> list[date]:
    values: list[date] = []
    current = start
    while len(values) < count:
        if current.weekday() < 5:
            values.append(current)
        current += timedelta(days=1)
    return values


def _bars(start: date, *, count: int = 30, close: str = "100.00") -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for day in _business_days(start, count):
        for symbol in ("XNAS:AAPL", "XNAS:MSFT", "XNAS:NVDA"):
            rows.append({
                "date": day.isoformat(),
                "symbol": symbol,
                "open": close,
                "high": close,
                "low": close,
                "close": close,
                "volume": "1000",
            })
    return rows


def test_same_content_is_idempotent_and_different_content_gets_snapshot(tmp_path):
    start = date(2026, 1, 2)
    end = _business_days(start, 30)[-1]
    as_of = end
    bars = _bars(start)

    first = _write_package(bars, [], start, end, as_of, tmp_path)
    retry = _write_package(bars, [], start, end, as_of, tmp_path)
    assert retry == first
    assert len([item for item in tmp_path.iterdir() if item.is_dir()]) == 1

    changed = [dict(row) for row in bars]
    changed[-1]["close"] = "101.00"
    changed_snapshot = _write_package(changed, [], start, end, as_of, tmp_path)
    assert changed_snapshot != first
    assert first.is_dir() and changed_snapshot.is_dir()
    assert "content-" in changed_snapshot.name


def test_snapshot_manifest_separates_capture_time_from_as_of_and_validates_hashes(tmp_path):
    start = date(2026, 2, 2)
    end = _business_days(start, 30)[-1]
    snapshot = _write_package(_bars(start), [], start, end, end, tmp_path)
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["as_of"] == end.isoformat()
    assert manifest["downloaded_at_utc"] == manifest["captured_at_utc"]
    assert manifest["schema_version"] == "raw-actions-v2"
    assert manifest["provider_id"] == "ohlc.io"
    assert manifest["content_sha256"]
    loaded = load_temporal_dataset(tmp_path)
    assert loaded.metadata["dataset_id"] == manifest["dataset_id"]
    assert loaded.metadata["content_sha256"] == manifest["content_sha256"]
    assert loaded.metadata["point_in_time_safe"] is False


def test_parent_selection_prefers_latest_confirmed_session_not_folder_name(tmp_path):
    early_start = date(2026, 3, 2)
    late_start = date(2026, 4, 1)
    early_end = _business_days(early_start, 30)[-1]
    late_end = _business_days(late_start, 30)[-1]
    early = _write_package(_bars(early_start), [], early_start, early_end, late_end, tmp_path)
    late = _write_package(_bars(late_start), [], late_start, late_end, late_end, tmp_path)

    loaded = load_temporal_dataset(tmp_path)
    assert early.is_dir() and late.is_dir()
    assert loaded.metadata["last_date"] == late_end.isoformat()
    assert loaded.metadata["dataset_id"] == json.loads((late / "manifest.json").read_text(encoding="utf-8"))["dataset_id"]


def test_concurrent_same_content_publishes_one_snapshot(tmp_path):
    start = date(2026, 5, 1)
    end = _business_days(start, 30)[-1]
    bars = _bars(start)

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: _write_package(bars, [], start, end, end, tmp_path), range(2)))

    assert results[0] == results[1]
    assert len([item for item in tmp_path.iterdir() if item.is_dir() and not item.name.startswith(".staging-")]) == 1


def test_interrupted_staging_directory_is_ignored_on_retry(tmp_path):
    (tmp_path / ".staging-interrupted").mkdir()
    start = date(2026, 6, 1)
    end = _business_days(start, 30)[-1]
    snapshot = _write_package(_bars(start), [], start, end, end, tmp_path)
    assert snapshot.is_dir()
    assert (tmp_path / ".staging-interrupted").is_dir()
