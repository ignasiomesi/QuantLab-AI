import csv
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

import pytest

from accounting import replay_trades_with_actions
from backtest import run_backtest
from temporal_data import (
    TEMPORAL_DATASET_KEY,
    TemporalDataIntegrityError,
    event_available_on,
    load_temporal_dataset,
    parse_raw_eod_payload,
)


def business_days(start: date, count: int) -> list[date]:
    values = []
    current = start
    while len(values) < count:
        if current.weekday() < 5:
            values.append(current)
        current += timedelta(days=1)
    return values


def write_temporal_fixture(root: Path) -> None:
    root.mkdir(parents=True)
    days = business_days(date(2024, 6, 3), 30)
    raw_path = root / "raw_bars.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["date", "symbol", "open", "high", "low", "close", "volume"])
        for current in days:
            for symbol in ("XNAS:AAPL", "XNAS:MSFT", "XNAS:NVDA"):
                close = "100.00" if symbol in {"XNAS:AAPL", "XNAS:NVDA"} and current < date(2024, 6, 10) else "10.00"
                writer.writerow([current.isoformat(), symbol, close, close, close, close, "1000"])

    events_path = root / "corporate_actions.json"
    events_path.write_text(json.dumps({"schema_version": "1", "events": [
        {
            "id": "split-aapl-fixture",
            "symbol": "AAPL",
            "action_type": "split",
            "ex_date": "2024-06-10",
            "availability_date": "2024-06-07",
            "split_from": "1",
            "split_to": "10",
        },
        {
            "id": "split-nvda-fixture",
            "symbol": "NVDA",
            "action_type": "split",
            "ex_date": "2024-06-10",
            "availability_date": "2024-06-07",
            "split_from": "1",
            "split_to": "10",
        },
        {
            "id": "dividend-aapl-fixture",
            "symbol": "AAPL",
            "action_type": "cash_dividend",
            "ex_date": "2024-06-12",
            "pay_date": "2024-06-20",
            "availability_date": "2024-06-05",
            "cash_amount": "1.00",
            "currency_code": "USD",
        },
    ]}, indent=2), encoding="utf-8")
    manifest = {
        "dataset_id": "fixture-raw-actions-2024",
        "dataset_version": "fixture-1",
        "provider": "fixture-only",
        "source": "fixture; no provider data",
        "downloaded_at_utc": "2024-07-15T00:00:00+00:00",
        "as_of": "2024-07-15",
        "as_of_method": "single_knowledge_cutoff",
        "raw_bars_file": raw_path.name,
        "corporate_actions_file": events_path.name,
        "raw_bars_sha256": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        "corporate_actions_sha256": hashlib.sha256(events_path.read_bytes()).hexdigest(),
        "point_in_time_safe": False,
        "notes": "Fixture ficticio para pruebas; no son cotizaciones reales.",
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def test_temporal_manifest_hashes_and_explicit_non_pit_status(tmp_path):
    root = tmp_path / "dataset"
    write_temporal_fixture(root)

    dataset = load_temporal_dataset(root)

    assert dataset.metadata["dataset_id"] == "fixture-raw-actions-2024"
    assert dataset.metadata["point_in_time_safe"] is False
    assert dataset.metadata["point_in_time_status"] == "as_of_bounded_not_proven"
    assert dataset.metadata["event_count"] == 3
    assert len(dataset.rows) == 30
    nvda_split = next(event for event in dataset.events if event["symbol"] == "NVDA" and event["action_type"] == "split")
    assert nvda_split["split_from"] == "1"
    assert nvda_split["split_to"] == "10"


def test_versioned_parent_resolves_latest_dataset(tmp_path):
    parent = tmp_path / "point_in_time"
    older = parent / "dataset-older"
    newer = parent / "dataset-newer"
    write_temporal_fixture(older)
    write_temporal_fixture(newer)

    manifest_path = newer / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["dataset_id"] = "fixture-raw-actions-newer"
    manifest["downloaded_at_utc"] = "2024-08-15T00:00:00+00:00"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    dataset = load_temporal_dataset(parent)

    assert dataset.metadata["dataset_id"] == "fixture-raw-actions-newer"


def test_event_availability_never_allows_future_knowledge(tmp_path):
    root = tmp_path / "dataset"
    write_temporal_fixture(root)
    events = load_temporal_dataset(root).events
    dividend = next(event for event in events if event["action_type"] == "cash_dividend")

    assert not event_available_on(dividend, "2024-06-04")
    assert event_available_on(dividend, "2024-06-05")
    assert event_available_on(dividend, "2024-06-12")


def test_raw_backtest_applies_split_and_dividend_once(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    write_temporal_fixture(root)
    monkeypatch.setenv("QUANTLAB_PIT_DATA_DIR", str(root))

    result = run_backtest(
        dataset=TEMPORAL_DATASET_KEY,
        symbol="AAPL",
        strategy="buy_hold",
        start_date="2024-06-03",
        end_date="2024-07-12",
        initial_cash="150",
    )
    buy, sell = result["trades"]
    metrics = result["metrics"]

    assert sell["quantity"] == pytest.approx(buy["quantity"] * 10, rel=1e-8)
    assert metrics["dividend_income"] == pytest.approx(sell["quantity"], rel=1e-8)
    assert metrics["pnl"] == pytest.approx(metrics["realized_pnl"] + metrics["unrealized_pnl"])
    assert metrics["cash"] == pytest.approx(metrics["equity"])
    assert all(
        decision["observed_through"] < decision["date"]
        for decision in result["decisions"]
    )

    nvda_result = run_backtest(
        dataset=TEMPORAL_DATASET_KEY,
        symbol="NVDA",
        strategy="buy_hold",
        start_date="2024-06-03",
        end_date="2024-07-12",
        initial_cash="150",
    )
    assert nvda_result["trades"][1]["quantity"] == pytest.approx(nvda_result["trades"][0]["quantity"] * 10, rel=1e-8)
    assert nvda_result["metrics"]["dividend_income"] == 0


def test_raw_parser_rejects_adjusted_response():
    payload = {"data": [{
        "symbol": "XNAS:AAPL", "date": "2024-06-03",
        "open": "100", "high": "101", "low": "99", "close": "100", "volume": "10",
        "adjustment": "total_return",
    }]}

    with pytest.raises(TemporalDataIntegrityError, match="raw"):
        parse_raw_eod_payload(payload, "XNAS:AAPL", date(2024, 6, 1), date(2024, 6, 5))


def test_split_replay_allows_serialized_quantity_rounding():
    replay = replay_trades_with_actions(
        [
            {"date": "2024-05-03", "symbol": "NVDA", "side": "BUY", "quantity": 0.0604735610, "price": 888.333945, "fee": 0.02},
            {"date": "2024-06-11", "symbol": "NVDA", "side": "SELL", "quantity": 0.6047356104, "price": 120.849545, "fee": 0.02},
        ],
        [
            {"id": "nvda-split-fixture", "symbol": "NVDA", "action_type": "split", "ex_date": "2024-06-10", "split_from": "1", "split_to": "10"},
        ],
    )

    assert replay.quantities == {}
