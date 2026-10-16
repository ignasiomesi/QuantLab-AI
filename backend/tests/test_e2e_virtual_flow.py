"""Validación E2E aislada de carteras virtuales.

Estas pruebas son deliberadamente independientes de los datos, modelos y
órdenes del laboratorio. Usan un SQLite temporal y un fixture congelado
identificado como tal; no son una afirmación de que el fixture sea un dataset
histórico point-in-time ni sustituyen la validación de OHLC.io.
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

import virtual_portfolios as portfolios
from virtual_portfolio_store import connection, list_operations, list_orders, list_positions


FIXTURE_DATASET_ID = "fixture-e2e-frozen-v1"
FIXTURE_DATASET_SHA = "fixture-e2e-sha256-v1"
ACTIVATION = "2026-01-05T12:00:00+00:00"
OBSERVED = "2026-01-05"
TARGET = "2026-01-06"


def _models() -> list[dict[str, str]]:
    return [
        {
            "model_id": f"{symbol.lower()}-fixture-champion",
            "model_version": "fixture-e2e-v1",
            "role": "CHAMPION",
            "lifecycle": "ACTIVE",
            "symbol": symbol,
            "registered_at_utc": "2026-01-01T00:00:00+00:00",
            "artifact_sha256": f"{symbol.lower()}-artifact",
            "metadata_sha256": f"{symbol.lower()}-metadata",
            "dataset_id": FIXTURE_DATASET_ID,
            "dataset_sha256": FIXTURE_DATASET_SHA,
        }
        for symbol in ("AAPL", "MSFT", "NVDA")
    ]


def _canonical_audit() -> dict[str, object]:
    return {
        "status": "ok",
        "symbols": {
            model["symbol"]: {
                "status": "canonical",
                "model_id": model["model_id"],
                "model_version": model["model_version"],
            }
            for model in _models()
        },
        "conflicts": [],
    }


def _dataset(*, include_target: bool = False, include_all_target_prices: bool = True) -> SimpleNamespace:
    rows: list[dict[str, object]] = [
        {
            "date": OBSERVED,
            "prices": {"AAPL": Decimal("10"), "MSFT": Decimal("20"), "NVDA": Decimal("30")},
            "volumes": {"AAPL": Decimal("100"), "MSFT": Decimal("100"), "NVDA": Decimal("100")},
        }
    ]
    if include_target:
        prices: dict[str, Decimal] = {"AAPL": Decimal("11"), "MSFT": Decimal("21"), "NVDA": Decimal("31")}
        if not include_all_target_prices:
            prices.pop("NVDA")
        rows.append(
            {
                "date": TARGET,
                "prices": prices,
                "volumes": {symbol: Decimal("100") for symbol in prices},
            }
        )
    return SimpleNamespace(
        rows=rows,
        events=[],
        metadata={
            "dataset_id": FIXTURE_DATASET_ID,
            "sha256": FIXTURE_DATASET_SHA,
            "point_in_time_safe": False,
            "point_in_time_status": "fixture_not_point_in_time_proven",
            "stale": False,
        },
    )


def _record(
    identifier: str,
    symbol: str,
    action: str,
    *,
    source: str,
    policy: str | None = None,
    target: str = TARGET,
    created: str = "2026-01-05T15:00:00+00:00",
    observed: str = OBSERVED,
) -> dict[str, object]:
    record: dict[str, object] = {
        "symbol": symbol,
        "model_id": f"{symbol.lower()}-fixture-champion",
        "model_version": "fixture-e2e-v1",
        "created_at_utc": created,
        "observed_through": observed,
        "target_session": target,
        "dataset_id": FIXTURE_DATASET_ID,
        "dataset_sha256": FIXTURE_DATASET_SHA,
        "status": "pending",
    }
    if source == "ml_forecast":
        record["forecast_id"] = identifier
        record["decision_action"] = action
    else:
        record["decision_id"] = identifier
        record["final_decision"] = action
        record["policy_version"] = policy
    return record


def _source_records() -> dict[str, dict[str, dict[str, object]]]:
    return {
        "ml-only": {
            "ml-buy-aapl": _record("ml-buy-aapl", "AAPL", "BUY", source="ml_forecast"),
            "ml-hold-msft": _record("ml-hold-msft", "MSFT", "HOLD", source="ml_forecast"),
            "ml-no-decision-nvda": _record("ml-no-decision-nvda", "NVDA", "NO_DECISION", source="ml_forecast"),
        },
        "multiagent-strict": {
            "strict-buy-aapl": _record(
                "strict-buy-aapl", "AAPL", "BUY", source="coordination_decision", policy="conservative-context-v1"
            ),
            "strict-hold-msft": _record(
                "strict-hold-msft", "MSFT", "HOLD", source="coordination_decision", policy="conservative-context-v1"
            ),
            "strict-no-decision-nvda": _record(
                "strict-no-decision-nvda", "NVDA", "NO_DECISION", source="coordination_decision", policy="conservative-context-v1"
            ),
        },
        "multiagent-partial": {
            "partial-buy-aapl": _record(
                "partial-buy-aapl", "AAPL", "BUY", source="coordination_decision", policy="partial-context-v1"
            ),
            "partial-hold-msft": _record(
                "partial-hold-msft", "MSFT", "HOLD", source="coordination_decision", policy="partial-context-v1"
            ),
            "partial-no-decision-nvda": _record(
                "partial-no-decision-nvda", "NVDA", "NO_DECISION", source="coordination_decision", policy="partial-context-v1"
            ),
        },
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture()
def isolated_e2e(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Create three active portfolios without touching any production store."""

    production_db = Path(__file__).resolve().parents[1] / "data" / "virtual-portfolios.sqlite3"
    production_before = (_sha256(production_db), production_db.stat().st_mtime_ns) if production_db.exists() else None

    dataset = _dataset()
    records = _source_records()
    monkeypatch.setenv("QUANTLAB_VIRTUAL_PORTFOLIO_DB", str(tmp_path / "e2e-virtual.sqlite3"))
    monkeypatch.setenv("QUANTLAB_ML_MEMORY_DB", str(tmp_path / "e2e-ml-memory.sqlite3"))
    monkeypatch.setattr(portfolios, "load_temporal_dataset", lambda: dataset)
    monkeypatch.setattr(portfolios, "list_model_versions", lambda limit=500: _models())
    monkeypatch.setattr(portfolios, "canonical_model_audit", lambda: _canonical_audit())
    # Feed the existing source adapter through its public store dependencies;
    # the production `_source_records` implementation remains under test.
    monkeypatch.setattr(portfolios, "list_forecasts", lambda limit=1000: list(records["ml-only"].values()))
    monkeypatch.setattr(
        portfolios,
        "list_decisions",
        lambda limit=1000: list(records["multiagent-strict"].values()) + list(records["multiagent-partial"].values()),
    )

    initialized = portfolios.initialize_portfolios()
    assert initialized["created"] == 3
    for portfolio_id in ("ml-only", "multiagent-strict", "multiagent-partial"):
        portfolios.activate_portfolio(portfolio_id)
    # Rebase activation to the frozen fixture timeline. This changes only the
    # temporary database and makes the temporal assertions deterministic.
    with connection(immediate=True) as con:
        con.execute(
            "UPDATE virtual_portfolios SET activated_at_utc = ?, last_mark_session = ?",
            (ACTIVATION, OBSERVED),
        )

    yield {
        "dataset": dataset,
        "records": records,
        "db": tmp_path / "e2e-virtual.sqlite3",
        "production_before": production_before,
    }

    if production_before is not None:
        assert production_db.exists()
        assert (_sha256(production_db), production_db.stat().st_mtime_ns) == production_before


def _eligible_ids(portfolio_id: str) -> list[str]:
    result = portfolios.autonomous_decision_candidates(
        portfolio_id,
        latest_session=OBSERVED,
        cutoff_utc=datetime(2026, 1, 5, 23, tzinfo=timezone.utc),
        audit=_canonical_audit(),
    )
    if portfolio_id == "ml-only":
        assert result["blocked"] == []
    else:
        # The shared coordination fixture intentionally contains the other
        # policy family too; those records must be blocked, never enqueued.
        assert result["blocked"]
        assert {item["reason"] for item in result["blocked"]} == {"policy_mismatch"}
        assert len(result["blocked"]) == 3
    return [str(item["decision_id"]) for item in result["eligible"]]


def test_complete_virtual_flow_is_isolated_deferred_and_accounting_consistent(isolated_e2e):
    """Exercise all three policies, dispositions, fills and ledger identities."""

    dataset = isolated_e2e["dataset"]
    for portfolio_id in ("ml-only", "multiagent-strict", "multiagent-partial"):
        decision_ids = _eligible_ids(portfolio_id)
        queued = portfolios.queue_decisions(portfolio_id, decision_ids)
        assert len(queued["orders"]) == 3
        assert sum(order["status"] == "pending" for order in queued["orders"]) == 1
        assert sum(order["status"] == "skipped" for order in queued["orders"]) == 2

        before_target = portfolios.settle_portfolio(portfolio_id)
        assert before_target["latest_session"] == OBSERVED
        assert list_operations(portfolio_id) == []
        assert any(order["status"] == "pending" for order in list_orders(portfolio_id))

    # The target close becomes available only after the pending orders exist.
    dataset.rows.append(
        {
            "date": TARGET,
            "prices": {"AAPL": Decimal("11"), "MSFT": Decimal("21"), "NVDA": Decimal("31")},
            "volumes": {"AAPL": Decimal("100"), "MSFT": Decimal("100"), "NVDA": Decimal("100")},
        }
    )

    for portfolio_id in ("ml-only", "multiagent-strict", "multiagent-partial"):
        settled = portfolios.settle_portfolio(portfolio_id)
        assert settled["mode"] == "PAPER_ONLY"
        assert settled["latest_session"] == TARGET
        assert len(list_operations(portfolio_id)) == 1
        order = next(item for item in list_orders(portfolio_id) if item["action"] == "BUY")
        assert order["status"] == "filled"
        assert Decimal(order["quantity"]) > 0
        assert Decimal(order["fee"]) == Decimal("0.02")
        assert Decimal(order["execution_price"]) == Decimal("11") * (Decimal("1") + Decimal("0.0005"))
        assert Decimal(settled["portfolio"]["cash"]) >= Decimal("0")
        assert settled["metrics"]["total_fees"] == pytest.approx(0.02, abs=1e-8)
        assert settled["metrics"]["equity"] == pytest.approx(
            settled["metrics"]["cash"] + settled["metrics"]["positions_value"], abs=1e-8
        )
        assert all(Decimal(position["quantity"]) > 0 for position in list_positions(portfolio_id))

        # A second settlement sees no pending target order and creates no
        # duplicate operation, while the immutable target snapshot remains.
        portfolios.settle_portfolio(portfolio_id)
        assert len(list_operations(portfolio_id)) == 1

    audit = portfolios.audit_virtual_portfolios()
    assert audit["mode"] == "PAPER_ONLY"
    assert audit["status"] == "ok"
    assert audit["issues"] == []
    assert {report["initial_cash"] for report in audit["portfolios"]} == {"15.00"}
    assert {report["operations"] for report in audit["portfolios"]} == {1}


def test_sell_realizes_result_and_does_not_create_short_position(isolated_e2e):
    dataset = isolated_e2e["dataset"]
    records = isolated_e2e["records"]
    portfolio_id = "ml-only"

    buy_ids = _eligible_ids(portfolio_id)
    portfolios.queue_decisions(portfolio_id, buy_ids)
    dataset.rows.append(
        {
            "date": TARGET,
            "prices": {"AAPL": Decimal("11"), "MSFT": Decimal("21"), "NVDA": Decimal("31")},
            "volumes": {"AAPL": Decimal("100"), "MSFT": Decimal("100"), "NVDA": Decimal("100")},
        }
    )
    portfolios.settle_portfolio(portfolio_id)

    records[portfolio_id] = {
        "ml-sell-aapl": _record(
            "ml-sell-aapl",
            "AAPL",
            "SELL",
            source="ml_forecast",
            target="2026-01-07",
            created="2026-01-06T15:00:00+00:00",
            observed=TARGET,
        )
    }
    dataset.rows.append(
        {
            "date": "2026-01-07",
            "prices": {"AAPL": Decimal("12"), "MSFT": Decimal("22"), "NVDA": Decimal("32")},
            "volumes": {"AAPL": Decimal("100"), "MSFT": Decimal("100"), "NVDA": Decimal("100")},
        }
    )
    sell_candidates = portfolios.autonomous_decision_candidates(
        portfolio_id,
        latest_session=TARGET,
        cutoff_utc=datetime(2026, 1, 6, 23, tzinfo=timezone.utc),
        audit=_canonical_audit(),
    )
    assert [item["decision_id"] for item in sell_candidates["eligible"]] == ["ml-sell-aapl"]
    portfolios.queue_decisions(portfolio_id, ["ml-sell-aapl"])
    final = portfolios.settle_portfolio(portfolio_id)

    assert list_positions(portfolio_id) == []
    assert len(list_operations(portfolio_id)) == 2
    assert final["metrics"]["total_fees"] == pytest.approx(0.04, abs=1e-8)
    assert final["metrics"]["realized_pnl"] != pytest.approx(0.0, abs=1e-8)
    assert all(Decimal(operation["quantity"]) > 0 for operation in list_operations(portfolio_id))


def test_safety_rejections_cover_missing_price_stale_cash_and_no_position(isolated_e2e):
    dataset = isolated_e2e["dataset"]
    records = isolated_e2e["records"]

    # SELL without a position is rejected and cannot create a short position.
    records["ml-only"] = {
        "sell-without-position": _record("sell-without-position", "AAPL", "SELL", source="ml_forecast")
    }
    portfolios.queue_decisions("ml-only", ["sell-without-position"])

    # An executable order with no available cash is rejected without an
    # operation. The order remains auditable in the temporary ledger.
    records["multiagent-strict"] = {
        "strict-buy-no-cash": _record(
            "strict-buy-no-cash", "AAPL", "BUY", source="coordination_decision", policy="conservative-context-v1"
        )
    }
    portfolios.queue_decisions("multiagent-strict", ["strict-buy-no-cash"])
    with connection(immediate=True) as con:
        con.execute("UPDATE virtual_portfolios SET cash = '0' WHERE portfolio_id = 'multiagent-strict'")

    # The partial portfolio receives a real BUY decision, but its target quote
    # is intentionally absent from this fixture.
    records["multiagent-partial"] = {
        "partial-buy-missing-price": _record(
            "partial-buy-missing-price", "NVDA", "BUY", source="coordination_decision", policy="partial-context-v1"
        )
    }
    portfolios.queue_decisions("multiagent-partial", ["partial-buy-missing-price"])
    dataset.rows.append(
        {
            "date": TARGET,
            "prices": {"AAPL": Decimal("11"), "MSFT": Decimal("21")},
            "volumes": {"AAPL": Decimal("100"), "MSFT": Decimal("100")},
        }
    )

    ml_result = portfolios.settle_portfolio("ml-only")
    strict_result = portfolios.settle_portfolio("multiagent-strict")
    partial_result = portfolios.settle_portfolio("multiagent-partial")
    ml_order = list_orders("ml-only")[0]
    strict_order = list_orders("multiagent-strict")[0]
    partial_order = list_orders("multiagent-partial")[0]

    assert ml_order["status"] == "rejected"
    assert ml_order["rejection_code"] == "position_unavailable"
    assert strict_order["status"] == "rejected"
    assert strict_order["rejection_code"] == "insufficient_cash"
    assert partial_order["status"] == "rejected"
    assert partial_order["rejection_code"] == "missing_price"
    assert ml_result["portfolio"]["cash"] == "15.00"
    assert strict_result["portfolio"]["cash"] == "0"
    assert partial_result["portfolio"]["cash"] == "15.00"
    assert list_operations("ml-only") == []
    assert list_operations("multiagent-strict") == []
    assert list_operations("multiagent-partial") == []

    # The stale-data guard is evaluated before any order settlement.
    records["ml-only"] = {
        "stale-buy": _record("stale-buy", "AAPL", "BUY", source="ml_forecast", target="2026-01-07", created="2026-01-06T15:00:00+00:00", observed=TARGET)
    }
    dataset.metadata["stale"] = True
    dataset.rows.append(
        {
            "date": "2026-01-07",
            "prices": {"AAPL": Decimal("12"), "MSFT": Decimal("22"), "NVDA": Decimal("32")},
            "volumes": {"AAPL": Decimal("100"), "MSFT": Decimal("100"), "NVDA": Decimal("100")},
        }
    )
    portfolios.queue_decisions("ml-only", ["stale-buy"])
    stale_result = portfolios.settle_portfolio("ml-only")
    stale_order = next(order for order in list_orders("ml-only") if order["decision_id"] == "stale-buy")
    assert stale_order["status"] == "rejected"
    assert stale_order["rejection_code"] == "stale_market_data"
    assert stale_result["portfolio"]["cash"] == "15.00"
    assert list_operations("ml-only") == []

