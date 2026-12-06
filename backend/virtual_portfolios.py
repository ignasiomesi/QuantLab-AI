"""Carteras virtuales persistentes y ejecución simulada auditable.

El módulo consume decisiones ya persistidas, pero no las modifica. Una
decisión solo se convierte en una orden cuando el usuario la encola después
de activar una cartera. Las órdenes BUY/SELL quedan pendientes hasta que la
sesión objetivo aparece en el snapshot histórico disponible.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal, ROUND_DOWN
import json
from typing import Any, Iterable, Mapping
from uuid import uuid4

from accounting import AccountingIntegrityError, calculate_accounting
from ml_evaluation_store import list_forecasts
from ml_memory import get_manual_model_selection, list_model_versions
from multiagent_coordinator_store import list_decisions
from market_calendar import is_nyse_session, next_nyse_session
from temporal_data import load_temporal_dataset
from virtual_portfolio_store import (
    connection,
    digest,
    get_portfolio,
    get_order,
    initialize,
    list_operations,
    list_orders,
    list_positions,
    list_snapshots,
    list_portfolios,
    stats,
)


ZERO = Decimal("0")
MONEY_QUANTUM = Decimal("0.00000001")
UNIVERSE = ("AAPL", "MSFT", "NVDA")
INITIAL_CASH = Decimal("15.00")
DEFAULT_FEE = Decimal("0.02")
DEFAULT_SLIPPAGE = Decimal("0.0005")
DEFAULT_MAX_ASSET_FRACTION = Decimal("0.35")
DEFAULT_STOP_LOSS_PCT = Decimal("0.05")
DEFAULT_TAKE_PROFIT_PCT = Decimal("0.10")

PORTFOLIO_DEFINITIONS: tuple[dict[str, str], ...] = (
    {
        "portfolio_id": "ml-only",
        "display_name": "ML_ONLY",
        "portfolio_type": "baseline",
        "policy_version": "ml-agent-canonical-v1",
        "decision_source": "ml_forecast",
    },
    {
        "portfolio_id": "multiagent-strict",
        "display_name": "MULTIAGENT_STRICT",
        "portfolio_type": "multiagent",
        "policy_version": "conservative-context-v1",
        "decision_source": "coordination_decision",
    },
    {
        "portfolio_id": "multiagent-partial",
        "display_name": "MULTIAGENT_PARTIAL",
        "portfolio_type": "multiagent",
        "policy_version": "partial-context-v1",
        "decision_source": "coordination_decision",
    },
)


class VirtualPortfolioError(ValueError):
    """Error de validación de una cartera o de una orden virtual."""


def _decimal(value: object) -> Decimal:
    result = value if isinstance(value, Decimal) else Decimal(str(value))
    if not result.is_finite():
        raise VirtualPortfolioError("El valor monetario no es finito.")
    return result


def _money(value: Decimal) -> Decimal:
    return value.quantize(MONEY_QUANTUM, rounding=ROUND_DOWN)


def _iso(value: object) -> str:
    return value.isoformat() if isinstance(value, (date, datetime)) else str(value)


def _parse_date(value: object) -> date:
    return value if isinstance(value, date) and not isinstance(value, datetime) else date.fromisoformat(str(value)[:10])


def _parse_datetime(value: object) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise VirtualPortfolioError("La fecha de decisión debe incluir zona horaria.")
    return parsed.astimezone(timezone.utc)


def _is_decision_before_activation(created_at_utc: datetime, activated_at_utc: object) -> bool:
    """Return True when a decision is not strictly after portfolio activation."""
    return created_at_utc <= _parse_datetime(activated_at_utc)


def canonical_model_map() -> dict[str, dict[str, Any]]:
    """Select one active Champion per symbol using an explicit registry rule.

    If duplicate AAPL artifacts exist, the rule is stable and auditable:
    ACTIVE + CHAMPION first, then earliest registry timestamp, then model id.
    The selected IDs are persisted in each portfolio configuration.
    """

    versions = [
        item for item in list_model_versions(limit=500)
        if str(item.get("role")) == "CHAMPION"
        and str(item.get("lifecycle")) == "ACTIVE"
        and str(item.get("symbol", "")).upper() in UNIVERSE
    ]
    selected: dict[str, dict[str, Any]] = {}
    for symbol in UNIVERSE:
        candidates = [item for item in versions if str(item.get("symbol", "")).upper() == symbol]
        if not candidates:
            raise VirtualPortfolioError(f"No existe un Champion ACTIVE registrado para {symbol}.")
        manual = get_manual_model_selection(symbol)
        if manual:
            chosen = next((item for item in candidates if str(item.get("model_id")) == str(manual.get("model_id"))), None)
            if chosen is None:
                raise VirtualPortfolioError(f"La selección manual de {symbol} no apunta a un Champion ACTIVE válido.")
            selection_rule = "manual_selection"
        else:
            chosen = min(candidates, key=lambda item: (str(item.get("registered_at_utc", "")), str(item.get("model_id", ""))))
            selection_rule = "ACTIVE_CHAMPION_then_earliest_registry_timestamp_then_model_id"
        selected[symbol] = {
            "model_id": chosen.get("model_id"),
            "model_version": chosen.get("model_version"),
            "artifact_sha256": chosen.get("artifact_sha256"),
            "metadata_sha256": chosen.get("metadata_sha256"),
            "dataset_id": chosen.get("dataset_id"),
            "dataset_sha256": chosen.get("dataset_sha256"),
            "role": chosen.get("role"),
            "lifecycle": chosen.get("lifecycle"),
            "registered_at_utc": chosen.get("registered_at_utc"),
            "selection_rule": selection_rule,
        }
    return selected


def canonical_model_audit() -> dict[str, Any]:
    """Audit canonical model identity without silently choosing a conflict.

    ``canonical_model_map`` remains backwards-compatible for the v0.6
    configuration.  Autonomous execution uses this stricter audit: more than
    one ACTIVE/CHAMPION artifact for a symbol is ambiguous and blocks BUY/SELL
    decisions until the registry is made explicit.
    """

    versions = [
        item for item in list_model_versions(limit=500)
        if str(item.get("role")) == "CHAMPION"
        and str(item.get("lifecycle")) == "ACTIVE"
        and str(item.get("symbol", "")).upper() in UNIVERSE
    ]
    symbols: dict[str, dict[str, Any]] = {}
    conflicts: list[dict[str, Any]] = []
    for symbol in UNIVERSE:
        candidates = [item for item in versions if str(item.get("symbol", "")).upper() == symbol]
        manual = get_manual_model_selection(symbol)
        if manual:
            chosen = next((item for item in candidates if str(item.get("model_id")) == str(manual.get("model_id"))), None)
            if chosen is None:
                reason = "invalid_manual_selection"
                symbols[symbol] = {
                    "status": "blocked",
                    "candidate_count": len(candidates),
                    "manual_selection": manual,
                    "reason": reason,
                }
                conflicts.append({"symbol": symbol, "reason": reason, "candidate_count": len(candidates)})
                continue
            symbols[symbol] = {
                "status": "canonical",
                "model_id": chosen.get("model_id"),
                "model_version": chosen.get("model_version"),
                "artifact_sha256": chosen.get("artifact_sha256"),
                "metadata_sha256": chosen.get("metadata_sha256"),
                "dataset_id": chosen.get("dataset_id"),
                "dataset_sha256": chosen.get("dataset_sha256"),
                "candidate_count": len(candidates),
                "selection_rule": "manual_selection",
                "selection": manual,
            }
            continue
        if len(candidates) == 1:
            chosen = candidates[0]
            symbols[symbol] = {
                "status": "canonical",
                "model_id": chosen.get("model_id"),
                "model_version": chosen.get("model_version"),
                "artifact_sha256": chosen.get("artifact_sha256"),
                "metadata_sha256": chosen.get("metadata_sha256"),
                "dataset_id": chosen.get("dataset_id"),
                "dataset_sha256": chosen.get("dataset_sha256"),
                "candidate_count": 1,
                "selection_rule": "exactly_one_ACTIVE_CHAMPION",
            }
            continue
        reason = "missing_active_champion" if not candidates else "ambiguous_active_champions"
        symbols[symbol] = {
            "status": "blocked",
            "candidate_count": len(candidates),
            "candidate_model_ids": sorted(str(item.get("model_id")) for item in candidates),
            "reason": reason,
        }
        conflicts.append({"symbol": symbol, "reason": reason, "candidate_count": len(candidates)})
    return {
        "status": "ok" if not conflicts else "blocked",
        "symbols": symbols,
        "conflicts": conflicts,
        "selection_rule": "exactly_one_ACTIVE_CHAMPION_per_symbol; no_implicit_tiebreaker",
    }


def _config_for(definition: Mapping[str, str], models: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "universe": list(UNIVERSE),
        "canonical_models": dict(models),
        "allocation_policy": {
            "name": "equal_virtual_budget_v1",
            "max_asset_fraction": str(DEFAULT_MAX_ASSET_FRACTION),
            "asset_budget": str(INITIAL_CASH / Decimal(len(UNIVERSE))),
            "description": "Cada activo puede utilizar como máximo un tercio del capital inicial y 35% del equity; se conserva el remanente.",
        },
        "execution_policy": {
            "fee": str(DEFAULT_FEE),
            "slippage_rate": str(DEFAULT_SLIPPAGE),
            "price_basis": "raw close de la sesión objetivo, con slippage aplicado una sola vez",
            "fractional_shares": True,
            "stop_loss_pct": str(DEFAULT_STOP_LOSS_PCT),
            "take_profit_pct": str(DEFAULT_TAKE_PROFIT_PCT),
        },
        "activation_policy": "No se convierten decisiones anteriores a activated_at_utc.",
    }


def initialize_portfolios() -> dict[str, Any]:
    """Create the three inactive records idempotently; no orders are created."""

    initialize()
    models = canonical_model_map()
    now = datetime.now(timezone.utc).isoformat()
    created = 0
    with connection(immediate=True) as con:
        for definition in PORTFOLIO_DEFINITIONS:
            configuration = _config_for(definition, models)
            config_digest = digest(configuration)
            existing = con.execute(
                "SELECT portfolio_id FROM virtual_portfolios WHERE portfolio_id = ?",
                (definition["portfolio_id"],),
            ).fetchone()
            if existing:
                continue
            con.execute(
                """INSERT INTO virtual_portfolios(
                    portfolio_id, display_name, portfolio_type, policy_version,
                    decision_source, status, initial_cash, cash, fee,
                    slippage_rate, max_asset_fraction, universe_size,
                    activated_at_utc, paused_at_utc, last_mark_session,
                    configuration_json, created_at_utc, updated_at_utc,
                    configuration_sha256
                ) VALUES (?, ?, ?, ?, ?, 'INACTIVE', ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?, ?, ?)""",
                (
                    definition["portfolio_id"], definition["display_name"], definition["portfolio_type"],
                    definition["policy_version"], definition["decision_source"], str(INITIAL_CASH),
                    str(INITIAL_CASH), str(DEFAULT_FEE), str(DEFAULT_SLIPPAGE),
                    str(DEFAULT_MAX_ASSET_FRACTION), len(UNIVERSE), json.dumps(configuration, ensure_ascii=False, sort_keys=True),
                    now, now, config_digest,
                ),
            )
            created += 1
    return {"created": created, "portfolios": list_portfolios(), "stats": stats(), "mode": "PAPER_ONLY"}


def _dataset_prices(dataset: Any, session: str) -> dict[str, Decimal]:
    rows = [row for row in dataset.rows if str(row.get("date")) == session]
    if not rows:
        raise VirtualPortfolioError(f"No existe un cierre raw confirmado para la sesión {session}.")
    return {symbol: _decimal(value) for symbol, value in dict(rows[0].get("prices", {})).items()}


def _latest_prices(dataset: Any) -> tuple[str, dict[str, Decimal]]:
    if not dataset.rows:
        raise VirtualPortfolioError("El dataset no contiene sesiones.")
    latest = str(dataset.rows[-1]["date"])
    return latest, _dataset_prices(dataset, latest)


def _source_records(portfolio: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    source = str(portfolio["decision_source"])
    if source == "ml_forecast":
        records = list_forecasts(1000)
    else:
        records = list_decisions(limit=1000)
    return {str(record.get("decision_id") or record.get("forecast_id")): record for record in records}


def _decision_id(record: Mapping[str, Any]) -> str:
    return str(record.get("decision_id") or record.get("forecast_id") or "")


def _decision_action(record: Mapping[str, Any]) -> str:
    return str(
        record.get("decision_action")
        or record.get("final_decision")
        or record.get("risk_action")
        or record.get("predicted_action")
        or "NO_DECISION"
    ).upper()


def _decision_created_at(record: Mapping[str, Any]) -> str:
    return str(record.get("created_at_utc") or record.get("generated_at_utc") or record.get("decision_timestamp_utc") or "")


def _decision_target(record: Mapping[str, Any]) -> str:
    return str(record.get("target_session") or record.get("target_date") or record.get("outcome_date") or "")[:10]


def _decision_observed(record: Mapping[str, Any]) -> str | None:
    value = record.get("observation_session") or record.get("observed_through") or record.get("observation_date")
    return str(value)[:10] if value else None


def _decision_source_payload(record: Mapping[str, Any], portfolio: Mapping[str, Any]) -> dict[str, Any]:
    report = dict(record)
    payload = {
        "decision_id": _decision_id(record),
        "decision_source": portfolio["decision_source"],
        "policy_version": portfolio["policy_version"],
        "symbol": str(record.get("symbol", "")).upper(),
        "action": _decision_action(record),
        "created_at_utc": _decision_created_at(record),
        "observation_session": _decision_observed(record),
        "target_session": _decision_target(record),
        "model_id": record.get("model_id") or record.get("reports", {}).get("quantitative", {}).get("model_id"),
        "model_version": record.get("model_version") or record.get("reports", {}).get("quantitative", {}).get("model_version"),
        "dataset_id": record.get("dataset_id") or record.get("dataset", {}).get("dataset_id"),
        "dataset_sha256": record.get("dataset_sha256") or record.get("dataset", {}).get("sha256"),
        "raw_decision_digest": digest(report),
    }
    return payload


def _record_model_id(record: Mapping[str, Any]) -> str | None:
    direct = record.get("model_id")
    if direct:
        return str(direct)
    reports = record.get("reports") or {}
    quantitative = reports.get("quantitative") if isinstance(reports, Mapping) else None
    if isinstance(quantitative, Mapping) and quantitative.get("model_id"):
        return str(quantitative["model_id"])
    return None


def autonomous_decision_candidates(
    portfolio_id: str,
    *,
    latest_session: str,
    cutoff_utc: datetime | None = None,
    audit: Mapping[str, Any] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Return only decisions that can be enqueued by the autonomous cycle.

    This function never writes to the source decision stores.  It treats a
    missing or conflicting model registry as a blocker for executable actions,
    while still allowing HOLD/ABSTAIN/NO_DECISION to be recorded as skipped
    dispositions when their temporal provenance is valid.
    """

    portfolio = get_portfolio(portfolio_id)
    if portfolio is None:
        raise VirtualPortfolioError("Cartera no encontrada.")
    if portfolio["status"] != "ACTIVE":
        return {"eligible": [], "blocked": []}
    latest = _parse_date(latest_session)
    cutoff = cutoff_utc.astimezone(timezone.utc) if cutoff_utc else datetime.now(timezone.utc)
    records = _source_records(portfolio)
    model_audit = dict(audit or canonical_model_audit())
    symbols_audit = model_audit.get("symbols", {})
    with connection() as con:
        existing = {
            str(row["idempotency_key"])
            for row in con.execute("SELECT idempotency_key FROM virtual_orders WHERE portfolio_id = ?", (portfolio_id,)).fetchall()
        }
        open_positions = _positions_map(con, portfolio_id)
    eligible: list[dict[str, Any]] = []
    blocked: list[dict[str, Any]] = []
    for record in records.values():
        identifier = _decision_id(record)
        symbol = str(record.get("symbol", "")).upper()
        action = _decision_action(record)
        target_text = _decision_target(record)
        created_text = _decision_created_at(record)
        if not identifier or symbol not in UNIVERSE or not target_text:
            continue
        key = f"{portfolio_id}:{identifier}:{target_text}"
        if key in existing:
            continue
        if str(record.get("status") or "pending") not in {"pending", ""}:
            continue
        try:
            created = _parse_datetime(created_text)
            target = _parse_date(target_text)
        except (TypeError, ValueError, VirtualPortfolioError):
            blocked.append({"decision_id": identifier, "symbol": symbol, "reason": "invalid_temporal_metadata"})
            continue
        activated = portfolio.get("activated_at_utc")
        if activated and _is_decision_before_activation(created, activated):
            blocked.append({"decision_id": identifier, "symbol": symbol, "reason": "decision_before_activation"})
            continue
        if created > cutoff:
            blocked.append({"decision_id": identifier, "symbol": symbol, "reason": "decision_after_cycle_cutoff"})
            continue
        if target <= latest:
            continue
        if not is_nyse_session(target):
            blocked.append({"decision_id": identifier, "symbol": symbol, "reason": "target_not_nyse_session"})
            continue
        observed = _decision_observed(record)
        if observed and _parse_date(observed) > latest:
            blocked.append({"decision_id": identifier, "symbol": symbol, "reason": "observation_after_latest_confirmed_session"})
            continue
        policy_ok = (
            portfolio["decision_source"] == "ml_forecast"
            or str(record.get("policy_version")) == str(portfolio["policy_version"])
        )
        if not policy_ok:
            blocked.append({"decision_id": identifier, "symbol": symbol, "reason": "policy_mismatch"})
            continue
        model_state = symbols_audit.get(symbol, {})
        record_model = _record_model_id(record)
        executable = action in {"BUY", "SELL"}
        if executable and model_state.get("status") != "canonical":
            blocked.append({"decision_id": identifier, "symbol": symbol, "reason": str(model_state.get("reason", "model_registry_blocked"))})
            continue
        if executable and str(record_model) != str(model_state.get("model_id")):
            blocked.append({"decision_id": identifier, "symbol": symbol, "reason": "model_not_canonical"})
            continue
        if action == "SELL":
            held = open_positions.get(symbol, {}).get("quantity", ZERO)
            if held <= ZERO:
                blocked.append({"decision_id": identifier, "symbol": symbol, "reason": "no_open_position_for_sell"})
                continue
        eligible.append({
            "decision_id": identifier,
            "symbol": symbol,
            "action": action,
            "target_session": target.isoformat(),
            "created_at_utc": created.isoformat(),
            "model_id": record_model,
            "policy_version": record.get("policy_version"),
        })
    eligible.sort(key=lambda item: (str(item["target_session"]), str(item["symbol"]), str(item["decision_id"])))
    blocked.sort(key=lambda item: (str(item.get("symbol")), str(item.get("decision_id"))))
    return {"eligible": eligible, "blocked": blocked}


def activate_portfolio(portfolio_id: str) -> dict[str, Any]:
    dataset = load_temporal_dataset()
    latest, prices = _latest_prices(dataset)
    initialize()
    now = datetime.now(timezone.utc).isoformat()
    with connection(immediate=True) as con:
        row = con.execute("SELECT * FROM virtual_portfolios WHERE portfolio_id = ?", (portfolio_id,)).fetchone()
        if row is None:
            raise VirtualPortfolioError("Cartera no encontrada. Inicializa primero las tres carteras.")
        if str(row["status"]) == "ACTIVE":
            return get_portfolio(portfolio_id) or {}
        con.execute(
            "UPDATE virtual_portfolios SET status = 'ACTIVE', activated_at_utc = COALESCE(activated_at_utc, ?), paused_at_utc = NULL, last_mark_session = COALESCE(last_mark_session, ?), updated_at_utc = ? WHERE portfolio_id = ?",
            (now, latest, now, portfolio_id),
        )
    mark_portfolio(portfolio_id, session=latest)
    return get_portfolio_details(portfolio_id)


def pause_portfolio(portfolio_id: str) -> dict[str, Any]:
    initialize()
    now = datetime.now(timezone.utc).isoformat()
    with connection(immediate=True) as con:
        row = con.execute("SELECT status FROM virtual_portfolios WHERE portfolio_id = ?", (portfolio_id,)).fetchone()
        if row is None:
            raise VirtualPortfolioError("Cartera no encontrada.")
        con.execute("UPDATE virtual_portfolios SET status = 'PAUSED', paused_at_utc = ?, updated_at_utc = ? WHERE portfolio_id = ?", (now, now, portfolio_id))
    return get_portfolio_details(portfolio_id)


def resume_portfolio(portfolio_id: str) -> dict[str, Any]:
    initialize()
    now = datetime.now(timezone.utc).isoformat()
    with connection(immediate=True) as con:
        row = con.execute("SELECT status FROM virtual_portfolios WHERE portfolio_id = ?", (portfolio_id,)).fetchone()
        if row is None:
            raise VirtualPortfolioError("Cartera no encontrada.")
        con.execute("UPDATE virtual_portfolios SET status = 'ACTIVE', paused_at_utc = NULL, updated_at_utc = ? WHERE portfolio_id = ?", (now, portfolio_id))
    return get_portfolio_details(portfolio_id)


def _append_order_event(con: Any, *, order_id: str, portfolio_id: str, event_type: str, reason: str | None, payload: Mapping[str, Any]) -> None:
    event_id = str(uuid4())
    con.execute(
        "INSERT INTO virtual_order_events(event_id, order_id, portfolio_id, event_type, event_at_utc, reason, payload_json, content_sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (event_id, order_id, portfolio_id, event_type, datetime.now(timezone.utc).isoformat(), reason, json.dumps(dict(payload), sort_keys=True, default=str), digest(dict(payload))),
    )


def queue_decisions(portfolio_id: str, decision_ids: Iterable[str]) -> dict[str, Any]:
    initialize()
    portfolio = get_portfolio(portfolio_id)
    if portfolio is None:
        raise VirtualPortfolioError("Cartera no encontrada. Inicializa primero las carteras.")
    if portfolio["status"] != "ACTIVE":
        raise VirtualPortfolioError("La cartera debe estar ACTIVE; la activación es manual y no ejecuta decisiones históricas.")
    records = _source_records(portfolio)
    requested = list(dict.fromkeys(str(item) for item in decision_ids))
    if not requested or len(requested) > 100:
        raise VirtualPortfolioError("Debes indicar entre 1 y 100 decision_ids.")
    queued: list[dict[str, Any]] = []
    with connection(immediate=True) as con:
        for identifier in requested:
            record = records.get(identifier)
            if record is None:
                raise VirtualPortfolioError(f"No se encontró la decisión {identifier} en el almacén compatible.")
            payload = _decision_source_payload(record, portfolio)
            symbol = str(payload["symbol"]).upper()
            target = str(payload["target_session"])
            if not identifier or symbol not in UNIVERSE or not target:
                raise VirtualPortfolioError(f"La decisión {identifier} carece de símbolo o sesión objetivo válida.")
            key = f"{portfolio_id}:{identifier}:{target}"
            existing = con.execute("SELECT * FROM virtual_orders WHERE idempotency_key = ?", (key,)).fetchone()
            if existing:
                queued.append(dict(existing))
                continue
            status = "pending"
            rejection_code = None
            rejection_reason = None
            activated = portfolio.get("activated_at_utc")
            if activated and _is_decision_before_activation(_parse_datetime(_decision_created_at(record)), activated):
                status = "rejected"
                rejection_code = "decision_before_activation"
                rejection_reason = "La decisión fue creada antes de la activación manual de la cartera."
            action = str(payload["action"])
            if action not in {"BUY", "SELL"}:
                status = "skipped"
                rejection_code = "non_executable_decision"
                rejection_reason = f"{action} no crea una orden; se conserva como disposición auditable."
            order_id = str(uuid4())
            order_record = {
                "order_id": order_id,
                "portfolio_id": portfolio_id,
                "decision_id": identifier,
                "decision_source": portfolio["decision_source"],
                "symbol": symbol,
                "action": action,
                "observation_session": payload.get("observation_session"),
                "target_session": target,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": status,
                "rejection_code": rejection_code,
                "rejection_reason": rejection_reason,
                "fee": str(portfolio["fee"]),
                "slippage_cost": "0",
                "risk": {"status": "not_yet_evaluated", "policy_version": "virtual-execution-risk-v1"},
                "decision": payload,
                "idempotency_key": key,
            }
            content_hash = digest({k: v for k, v in order_record.items() if k not in {"created_at_utc", "order_id"}})
            con.execute(
                """INSERT INTO virtual_orders(
                    order_id, portfolio_id, decision_id, decision_source, symbol, action,
                    observation_session, target_session, created_at_utc, status,
                    rejection_code, rejection_reason, reference_price, execution_price,
                    quantity, fee, slippage_cost, cash_delta, position_delta,
                    model_id, model_version, dataset_id, dataset_sha256, risk_json,
                    decision_json, idempotency_key, content_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?, '0', NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (order_id, portfolio_id, identifier, portfolio["decision_source"], symbol, action,
                 payload.get("observation_session"), target, order_record["created_at_utc"], status,
                 rejection_code, rejection_reason, str(portfolio["fee"]), payload.get("model_id"),
                 payload.get("model_version"), payload.get("dataset_id"), payload.get("dataset_sha256"),
                 json.dumps(order_record["risk"], sort_keys=True), json.dumps(payload, sort_keys=True), key, content_hash),
            )
            _append_order_event(con, order_id=order_id, portfolio_id=portfolio_id, event_type="queued" if status == "pending" else status, reason=rejection_reason, payload=order_record)
            queued.append(order_record)
    return {"mode": "PAPER_ONLY", "portfolio_id": portfolio_id, "orders": queued, "stats": stats()}


def _risk_exit_thresholds(portfolio: Mapping[str, Any]) -> tuple[Decimal | None, Decimal | None]:
    config = portfolio.get("configuration") or {}
    execution_policy = config.get("execution_policy") if isinstance(config, Mapping) else {}
    if not isinstance(execution_policy, Mapping):
        execution_policy = {}

    def _resolve(key: str, default: Decimal) -> Decimal | None:
        if key not in execution_policy:
            return default
        raw = execution_policy.get(key)
        if raw is None or raw == "":
            return None
        value = _decimal(raw)
        return value if value > ZERO else None

    return _resolve("stop_loss_pct", DEFAULT_STOP_LOSS_PCT), _resolve("take_profit_pct", DEFAULT_TAKE_PROFIT_PCT)


def evaluate_position_risk_exits(
    portfolio_id: str,
    *,
    latest_session: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Evaluate confirmed EOD closes against position average_cost for stop-loss / take-profit.

    Orders are scheduled for ``next_nyse_session(observed_session)`` to strictly
    prevent look-ahead bias, with ``decision_source = 'risk_exit_policy'``.
    """

    initialize()
    portfolio = get_portfolio(portfolio_id)
    if portfolio is None:
        raise VirtualPortfolioError("Cartera no encontrada.")
    if portfolio["status"] != "ACTIVE":
        return {"mode": "PAPER_ONLY", "portfolio_id": portfolio_id, "orders": [], "triggered": []}
    stop_loss_pct, take_profit_pct = _risk_exit_thresholds(portfolio)
    if stop_loss_pct is None and take_profit_pct is None:
        return {"mode": "PAPER_ONLY", "portfolio_id": portfolio_id, "orders": [], "triggered": []}
    dataset = load_temporal_dataset()
    latest, _ = _latest_prices(dataset)
    observed = latest_session or latest
    if _parse_date(observed) > _parse_date(latest):
        raise VirtualPortfolioError("No se puede evaluar protección de riesgo sobre una sesión futura no confirmada.")
    if bool(dataset.metadata.get("stale")):
        return {"mode": "PAPER_ONLY", "portfolio_id": portfolio_id, "orders": [], "triggered": [], "skipped_reason": "stale_market_data"}
    prices = _dataset_prices(dataset, observed)
    target = next_nyse_session(_parse_date(observed)).isoformat()
    triggered: list[dict[str, Any]] = []
    created_orders: list[dict[str, Any]] = []

    with connection(immediate=not dry_run) as con:
        positions = _positions_map(con, portfolio_id)
        for symbol, position in sorted(positions.items()):
            quantity = position["quantity"]
            cost_basis = position["cost_basis"]
            if quantity <= ZERO or cost_basis <= ZERO or symbol not in prices:
                continue
            average_cost = cost_basis / quantity
            close_price = prices[symbol]
            return_pct = (close_price - average_cost) / average_cost
            trigger: str | None = None
            if stop_loss_pct is not None and return_pct <= -stop_loss_pct:
                trigger = "stop_loss"
            elif take_profit_pct is not None and return_pct >= take_profit_pct:
                trigger = "take_profit"
            if trigger is None:
                continue

            decision_id = f"risk-exit:{trigger}:{symbol}:{observed}"
            key = f"{portfolio_id}:{decision_id}:{target}"
            existing = con.execute(
                "SELECT * FROM virtual_orders WHERE idempotency_key = ? OR (portfolio_id = ? AND symbol = ? AND action = 'SELL' AND target_session = ? AND status = 'pending')",
                (key, portfolio_id, symbol, target),
            ).fetchone()
            summary = {
                "trigger": trigger,
                "decision_id": decision_id,
                "symbol": symbol,
                "observation_session": observed,
                "target_session": target,
                "average_cost": str(_money(average_cost)),
                "close_price": str(close_price),
                "return_pct": str(return_pct.quantize(Decimal("0.000001"))),
                "stop_loss_pct": str(stop_loss_pct) if stop_loss_pct is not None else None,
                "take_profit_pct": str(take_profit_pct) if take_profit_pct is not None else None,
            }
            if existing:
                continue
            triggered.append(summary)
            if dry_run:
                continue

            order_id = str(uuid4())
            now = datetime.now(timezone.utc).isoformat()
            payload = {
                **summary,
                "decision_source": "risk_exit_policy",
                "policy_version": portfolio["policy_version"],
                "action": "SELL",
                "created_at_utc": now,
                "dataset_id": dataset.metadata.get("dataset_id"),
                "dataset_sha256": dataset.metadata.get("sha256"),
            }
            risk_payload = {
                "status": "approved",
                "policy_version": "virtual-execution-risk-v1",
                "trigger": trigger,
                "stop_loss_pct": summary["stop_loss_pct"],
                "take_profit_pct": summary["take_profit_pct"],
                "return_pct": summary["return_pct"],
            }
            order_record = {
                "order_id": order_id,
                "portfolio_id": portfolio_id,
                "decision_id": decision_id,
                "decision_source": "risk_exit_policy",
                "symbol": symbol,
                "action": "SELL",
                "observation_session": observed,
                "target_session": target,
                "created_at_utc": now,
                "status": "pending",
                "rejection_code": None,
                "rejection_reason": None,
                "fee": str(portfolio["fee"]),
                "slippage_cost": "0",
                "risk": risk_payload,
                "decision": payload,
                "idempotency_key": key,
            }
            content_hash = digest({k: v for k, v in order_record.items() if k not in {"created_at_utc", "order_id"}})
            con.execute(
                """INSERT INTO virtual_orders(
                    order_id, portfolio_id, decision_id, decision_source, symbol, action,
                    observation_session, target_session, created_at_utc, status,
                    rejection_code, rejection_reason, reference_price, execution_price,
                    quantity, fee, slippage_cost, cash_delta, position_delta,
                    model_id, model_version, dataset_id, dataset_sha256, risk_json,
                    decision_json, idempotency_key, content_sha256
                ) VALUES (?, ?, ?, 'risk_exit_policy', ?, 'SELL', ?, ?, ?, 'pending', NULL, NULL, NULL, NULL, NULL, ?, '0', NULL, NULL, NULL, 'risk-exit-v1', ?, ?, ?, ?, ?, ?)""",
                (
                    order_id, portfolio_id, decision_id, symbol, observed, target, now,
                    str(portfolio["fee"]), dataset.metadata.get("dataset_id"), dataset.metadata.get("sha256"),
                    json.dumps(risk_payload, sort_keys=True), json.dumps(payload, sort_keys=True), key, content_hash,
                ),
            )
            reason_text = (
                f"Stop-loss activado ({summary['return_pct']} <= -{summary['stop_loss_pct']})."
                if trigger == "stop_loss"
                else f"Take-profit activado ({summary['return_pct']} >= +{summary['take_profit_pct']})."
            )
            _append_order_event(con, order_id=order_id, portfolio_id=portfolio_id, event_type="queued", reason=reason_text, payload=order_record)
            created_orders.append(order_record)

    return {
        "mode": "PAPER_ONLY",
        "portfolio_id": portfolio_id,
        "orders": created_orders,
        "triggered": triggered,
        "stats": stats(),
    }


def _positions_map(con: Any, portfolio_id: str) -> dict[str, dict[str, Decimal]]:
    rows = con.execute("SELECT * FROM virtual_positions WHERE portfolio_id = ?", (portfolio_id,)).fetchall()
    return {
        str(row["symbol"]): {
            "quantity": _decimal(row["quantity"]),
            "cost_basis": _decimal(row["cost_basis"]),
            "dividends_received": _decimal(row["dividends_received"]),
        }
        for row in rows
    }


def _sync_actions(con: Any, portfolio: Mapping[str, Any], events: list[Mapping[str, Any]], until_session: str) -> None:
    previous = str(portfolio.get("last_mark_session") or portfolio.get("activated_at_utc") or "0001-01-01")[:10]
    target = _parse_date(until_session)
    positions = _positions_map(con, str(portfolio["portfolio_id"]))
    relevant: list[Mapping[str, Any]] = []
    for event in events:
        ex_date = str(event.get("ex_date", ""))
        if not ex_date:
            continue
        pay_date = str(event.get("pay_date") or ex_date)
        if not (previous < ex_date <= until_session or previous < pay_date <= until_session):
            continue
        relevant.append(event)
    for event in sorted(relevant, key=lambda item: (min(str(item.get("ex_date")), str(item.get("pay_date") or item.get("ex_date"))), str(item.get("action_type")), str(item.get("id")))):
        event_id = str(event["id"])
        action_type = str(event["action_type"])
        if action_type == "split":
            already = con.execute("SELECT 1 FROM virtual_applied_actions WHERE portfolio_id = ? AND event_id = ? AND stage = 'split'", (portfolio["portfolio_id"], event_id)).fetchone()
            if already:
                continue
            symbol = str(event["symbol"])
            position = positions.get(symbol)
            if position and position["quantity"] > ZERO:
                ratio = _decimal(event["split_to"]) / _decimal(event["split_from"])
                position["quantity"] = _money(position["quantity"] * ratio)
                con.execute("UPDATE virtual_positions SET quantity = ?, updated_at_utc = ? WHERE portfolio_id = ? AND symbol = ?", (str(position["quantity"]), datetime.now(timezone.utc).isoformat(), portfolio["portfolio_id"], symbol))
            payload = {"event_id": event_id, "symbol": symbol, "ratio": f"{event['split_to']}:{event['split_from']}", "ex_date": event["ex_date"]}
            con.execute("INSERT INTO virtual_applied_actions(portfolio_id,event_id,stage,applied_at_utc,payload_json,content_sha256) VALUES (?, ?, 'split', ?, ?, ?)", (portfolio["portfolio_id"], event_id, datetime.now(timezone.utc).isoformat(), json.dumps(payload, sort_keys=True), digest(payload)))
        elif action_type == "cash_dividend":
            ex_date = str(event["ex_date"])
            pay_date = str(event["pay_date"])
            existing = con.execute("SELECT * FROM virtual_dividend_entitlements WHERE portfolio_id = ? AND event_id = ?", (portfolio["portfolio_id"], event_id)).fetchone()
            if not existing and previous < ex_date <= until_session:
                quantity = positions.get(str(event["symbol"]), {}).get("quantity", ZERO)
                con.execute("INSERT INTO virtual_dividend_entitlements(portfolio_id,event_id,symbol,ex_date,pay_date,quantity,cash_amount,paid) VALUES (?, ?, ?, ?, ?, ?, ?, 0)", (portfolio["portfolio_id"], event_id, event["symbol"], ex_date, pay_date, str(quantity), str(event["cash_amount"])))
            if pay_date <= until_session and previous < pay_date:
                entitlement = con.execute("SELECT * FROM virtual_dividend_entitlements WHERE portfolio_id = ? AND event_id = ?", (portfolio["portfolio_id"], event_id)).fetchone()
                if entitlement and not bool(entitlement["paid"]):
                    income = _decimal(entitlement["quantity"]) * _decimal(entitlement["cash_amount"])
                    if income:
                        current_cash = _decimal(portfolio["cash"]) + income
                        con.execute("UPDATE virtual_portfolios SET cash = ?, updated_at_utc = ? WHERE portfolio_id = ?", (str(current_cash), datetime.now(timezone.utc).isoformat(), portfolio["portfolio_id"]))
                        portfolio["cash"] = str(current_cash)
                        position = positions.get(str(event["symbol"]))
                        if position:
                            position["dividends_received"] += income
                            con.execute("UPDATE virtual_positions SET dividends_received = ?, updated_at_utc = ? WHERE portfolio_id = ? AND symbol = ?", (str(position["dividends_received"]), datetime.now(timezone.utc).isoformat(), portfolio["portfolio_id"], event["symbol"]))
                    con.execute("UPDATE virtual_dividend_entitlements SET paid = 1, paid_at_utc = ? WHERE portfolio_id = ? AND event_id = ?", (datetime.now(timezone.utc).isoformat(), portfolio["portfolio_id"], event_id))
    con.execute("UPDATE virtual_portfolios SET last_mark_session = ?, updated_at_utc = ? WHERE portfolio_id = ?", (until_session, datetime.now(timezone.utc).isoformat(), portfolio["portfolio_id"]))
    portfolio["last_mark_session"] = until_session


def _operations_for(con: Any, portfolio_id: str) -> list[dict[str, Any]]:
    return [dict(row) for row in con.execute("SELECT * FROM virtual_operations WHERE portfolio_id = ? ORDER BY session, recorded_at_utc", (portfolio_id,)).fetchall()]


def _snapshots_for(con: Any, portfolio_id: str) -> list[dict[str, Any]]:
    return [dict(row) for row in con.execute("SELECT * FROM virtual_equity_snapshots WHERE portfolio_id = ? ORDER BY session", (portfolio_id,)).fetchall()]


def _metrics_in_transaction(con: Any, portfolio: Mapping[str, Any], dataset: Any, session: str | None = None) -> Any:
    selected_session = session or str(dataset.rows[-1]["date"])
    prices = _dataset_prices(dataset, selected_session)
    positions_raw = _positions_map(con, str(portfolio["portfolio_id"]))
    positions = {symbol: item["quantity"] for symbol, item in positions_raw.items() if item["quantity"] > ZERO}
    operations = _operations_for(con, str(portfolio["portfolio_id"]))
    trades = [
        {"date": row["session"], "symbol": row["symbol"], "side": row["side"], "quantity": row["quantity"], "price": row["execution_price"], "fee": row["fee"]}
        for row in operations
    ]
    snapshots = _snapshots_for(con, str(portfolio["portfolio_id"]))
    return calculate_accounting(
        initial_cash=portfolio["initial_cash"], cash=portfolio["cash"], positions=positions,
        prices=prices, trades=trades, snapshots=snapshots, corporate_actions=dataset.events,
    )


def _insert_snapshot(con: Any, portfolio: Mapping[str, Any], dataset: Any, session: str) -> dict[str, Any]:
    metrics = _metrics_in_transaction(con, portfolio, dataset, session)
    values = metrics.as_dict()
    metadata = dataset.metadata
    payload = {
        "portfolio_id": portfolio["portfolio_id"], "session": session, "cash": values["cash"],
        "positions_value": values["positions_value"], "equity": values["equity"],
        "realized_pnl": values["realized_pnl"], "unrealized_pnl": values["unrealized_pnl"],
        "total_fees": values["total_fees"], "dividend_income": values["dividend_income"],
        "max_drawdown_value": values["max_drawdown_value"], "max_drawdown_pct": values["max_drawdown_pct"],
        "peak_equity": values["peak_equity"], "dataset_id": metadata.get("dataset_id"), "dataset_sha256": metadata.get("sha256"),
    }
    content_hash = digest(payload)
    existing = con.execute("SELECT * FROM virtual_equity_snapshots WHERE portfolio_id = ? AND session = ? AND dataset_sha256 IS ?", (portfolio["portfolio_id"], session, metadata.get("sha256"))).fetchone()
    if existing:
        return dict(existing)
    snapshot_id = str(uuid4())
    con.execute(
        """INSERT INTO virtual_equity_snapshots(
            snapshot_id, portfolio_id, session, observed_at_utc, cash,
            positions_value, equity, realized_pnl, unrealized_pnl, total_fees,
            dividend_income, max_drawdown_value, max_drawdown_pct, peak_equity,
            dataset_id, dataset_sha256, content_sha256
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (snapshot_id, portfolio["portfolio_id"], session, datetime.now(timezone.utc).isoformat(),
         str(values["cash"]), str(values["positions_value"]), str(values["equity"]), str(values["realized_pnl"]),
         str(values["unrealized_pnl"]), str(values["total_fees"]), str(values["dividend_income"]),
         str(values["max_drawdown_value"]), str(values["max_drawdown_pct"]), str(values["peak_equity"]),
         metadata.get("dataset_id"), metadata.get("sha256"), content_hash),
    )
    return {**payload, "snapshot_id": snapshot_id, "observed_at_utc": datetime.now(timezone.utc).isoformat()}


def mark_portfolio(portfolio_id: str, *, session: str | None = None) -> dict[str, Any]:
    portfolio = get_portfolio(portfolio_id)
    if portfolio is None:
        raise VirtualPortfolioError("Cartera no encontrada.")
    dataset = load_temporal_dataset()
    latest, _ = _latest_prices(dataset)
    selected = session or latest
    if _parse_date(selected) > _parse_date(latest):
        raise VirtualPortfolioError("No se puede marcar una sesión futura no confirmada.")
    with connection(immediate=True) as con:
        current = con.execute("SELECT * FROM virtual_portfolios WHERE portfolio_id = ?", (portfolio_id,)).fetchone()
        if current is None:
            raise VirtualPortfolioError("Cartera no encontrada.")
        state = dict(current)
        _sync_actions(con, state, list(dataset.events), selected)
        _insert_snapshot(con, state, dataset, selected)
    return get_portfolio_details(portfolio_id, mark=False)


def _apply_rejection(con: Any, order: Mapping[str, Any], code: str, reason: str, risk: Mapping[str, Any]) -> None:
    con.execute("UPDATE virtual_orders SET status = 'rejected', rejection_code = ?, rejection_reason = ?, risk_json = ? WHERE order_id = ? AND status = 'pending'", (code, reason, json.dumps(dict(risk), sort_keys=True), order["order_id"]))
    _append_order_event(con, order_id=str(order["order_id"]), portfolio_id=str(order["portfolio_id"]), event_type="rejected", reason=reason, payload={"code": code, "risk": dict(risk)})


def _settle_order(con: Any, portfolio: Mapping[str, Any], order: Mapping[str, Any], dataset: Any, prices: Mapping[str, Decimal]) -> None:
    symbol = str(order["symbol"])
    action = str(order["action"])
    current_positions = _positions_map(con, str(portfolio["portfolio_id"]))
    position = current_positions.get(symbol)
    cash = _decimal(portfolio["cash"])
    fee = _decimal(portfolio["fee"])
    reference = _decimal(prices[symbol])
    max_fraction = _decimal(portfolio["max_asset_fraction"])
    risk: dict[str, Any] = {"policy_version": "virtual-execution-risk-v1", "checked_at_utc": datetime.now(timezone.utc).isoformat(), "max_asset_fraction": str(max_fraction)}
    if action == "BUY":
        if position and position["quantity"] > ZERO:
            _apply_rejection(con, order, "position_already_open", "La política de riesgo no duplica una entrada mientras existe posición.", {**risk, "status": "blocked"})
            return
        current_values = {key: item["quantity"] * _decimal(prices.get(key, ZERO)) for key, item in current_positions.items()}
        equity_before = cash + sum(current_values.values(), ZERO)
        budget = min(_decimal(portfolio["initial_cash"]) / Decimal(str(portfolio["universe_size"])), equity_before * max_fraction, cash - fee)
        execution = reference * (Decimal("1") + _decimal(portfolio["slippage_rate"]))
        quantity = _money(budget / execution) if execution > ZERO and budget > ZERO else ZERO
        total = quantity * execution + fee
        if quantity <= ZERO or total > cash + MONEY_QUANTUM:
            _apply_rejection(con, order, "insufficient_cash", "Efectivo virtual insuficiente después de comisión y deslizamiento.", {**risk, "status": "blocked", "cash": str(cash), "required": str(total)})
            return
        new_cash = cash - total
        new_cost = (position["cost_basis"] if position else ZERO) + quantity * execution + fee
        con.execute("INSERT INTO virtual_positions(portfolio_id,symbol,quantity,cost_basis,dividends_received,updated_at_utc) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(portfolio_id,symbol) DO UPDATE SET quantity=excluded.quantity,cost_basis=excluded.cost_basis,updated_at_utc=excluded.updated_at_utc", (portfolio["portfolio_id"], symbol, str(quantity), str(new_cost), str(position["dividends_received"] if position else ZERO), datetime.now(timezone.utc).isoformat()))
        cash_delta = -total
        position_delta = quantity
    elif action == "SELL":
        if not position or position["quantity"] <= ZERO:
            _apply_rejection(con, order, "position_unavailable", "No existe posición para vender; se evita una posición corta.", {**risk, "status": "blocked"})
            return
        quantity = position["quantity"]
        execution = reference * (Decimal("1") - _decimal(portfolio["slippage_rate"]))
        proceeds = quantity * execution - fee
        if proceeds < ZERO:
            _apply_rejection(con, order, "negative_proceeds", "La liquidación produciría efectivo negativo.", {**risk, "status": "blocked"})
            return
        con.execute("DELETE FROM virtual_positions WHERE portfolio_id = ? AND symbol = ?", (portfolio["portfolio_id"], symbol))
        cash_delta = proceeds
        position_delta = -quantity
        total = fee
    else:
        _apply_rejection(con, order, "invalid_action", "La orden no contiene BUY o SELL ejecutable.", {**risk, "status": "blocked"})
        return
    operation_id = str(uuid4())
    session = str(order["target_session"])
    slippage_cost = abs(reference - execution) * quantity
    provenance = {
        "decision_id": order["decision_id"], "decision_source": order["decision_source"],
        "observation_session": order["observation_session"], "target_session": session,
        "model_id": order["model_id"], "model_version": order["model_version"],
        "dataset_id": dataset.metadata.get("dataset_id"), "dataset_sha256": dataset.metadata.get("sha256"),
        "risk": {**risk, "status": "approved"}, "execution_mode": "deferred_eod_raw_close",
    }
    con.execute("UPDATE virtual_portfolios SET cash = ?, updated_at_utc = ? WHERE portfolio_id = ?", (str(cash + cash_delta), datetime.now(timezone.utc).isoformat(), portfolio["portfolio_id"]))
    content = {"operation_id": operation_id, "order_id": order["order_id"], "session": session, "symbol": symbol, "side": action, "quantity": str(quantity), "execution_price": str(execution), "fee": str(total if action == "SELL" else fee)}
    con.execute("UPDATE virtual_orders SET status = 'filled', reference_price = ?, execution_price = ?, quantity = ?, fee = ?, slippage_cost = ?, cash_delta = ?, position_delta = ?, risk_json = ? WHERE order_id = ? AND status = 'pending'", (str(reference), str(execution), str(quantity), str(total if action == "SELL" else fee), str(slippage_cost), str(cash_delta), str(position_delta), json.dumps({**risk, "status": "approved"}, sort_keys=True), order["order_id"]))
    con.execute("INSERT INTO virtual_operations(operation_id,order_id,portfolio_id,session,recorded_at_utc,symbol,side,quantity,reference_price,execution_price,fee,slippage_cost,cash_delta,position_delta,decision_id,decision_source,dataset_id,dataset_sha256,provenance_json,content_sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (operation_id, order["order_id"], portfolio["portfolio_id"], session, datetime.now(timezone.utc).isoformat(), symbol, action, str(quantity), str(reference), str(execution), str(total if action == "SELL" else fee), str(slippage_cost), str(cash_delta), str(position_delta), order["decision_id"], order["decision_source"], dataset.metadata.get("dataset_id"), dataset.metadata.get("sha256"), json.dumps(provenance, sort_keys=True), digest(content)))
    _append_order_event(con, order_id=str(order["order_id"]), portfolio_id=str(portfolio["portfolio_id"]), event_type="filled", reason="Ejecución EOD virtual diferida con precio raw disponible.", payload={"operation_id": operation_id, **provenance})
    portfolio["cash"] = str(cash + cash_delta)


def settle_portfolio(portfolio_id: str) -> dict[str, Any]:
    portfolio = get_portfolio(portfolio_id)
    if portfolio is None:
        raise VirtualPortfolioError("Cartera no encontrada.")
    if portfolio["status"] != "ACTIVE":
        raise VirtualPortfolioError("La cartera no está ACTIVE; una pausa detiene la ejecución virtual.")
    dataset = load_temporal_dataset()
    latest, latest_prices = _latest_prices(dataset)
    with connection(immediate=True) as con:
        current = dict(con.execute("SELECT * FROM virtual_portfolios WHERE portfolio_id = ?", (portfolio_id,)).fetchone())
        rows = con.execute("SELECT * FROM virtual_orders WHERE portfolio_id = ? AND status = 'pending' AND target_session <= ? ORDER BY target_session, symbol, order_id", (portfolio_id, latest)).fetchall()
        if bool(dataset.metadata.get("stale")):
            for row in rows:
                _apply_rejection(con, dict(row), "stale_market_data", "El snapshot de mercado está desactualizado; no se ejecuta una orden incompleta.", {"status": "blocked", "dataset_stale": True})
            rows = []
        for row in rows:
            order = dict(row)
            _sync_actions(con, current, list(dataset.events), str(order["target_session"]))
            current = dict(con.execute("SELECT * FROM virtual_portfolios WHERE portfolio_id = ?", (portfolio_id,)).fetchone())
            if order["symbol"] not in latest_prices:
                _apply_rejection(con, order, "missing_price", "No existe precio raw para el símbolo en la sesión objetivo.", {"status": "blocked"})
                continue
            _settle_order(con, current, order, dataset, _dataset_prices(dataset, str(order["target_session"])))
        current = dict(con.execute("SELECT * FROM virtual_portfolios WHERE portfolio_id = ?", (portfolio_id,)).fetchone())
        _sync_actions(con, current, list(dataset.events), latest)
        current = dict(con.execute("SELECT * FROM virtual_portfolios WHERE portfolio_id = ?", (portfolio_id,)).fetchone())
        _insert_snapshot(con, current, dataset, latest)
    return get_portfolio_details(portfolio_id, mark=False)


def _detail_from_state(portfolio_id: str, dataset: Any) -> dict[str, Any]:
    portfolio = get_portfolio(portfolio_id)
    if portfolio is None:
        raise VirtualPortfolioError("Cartera no encontrada.")
    latest, prices = _latest_prices(dataset)
    with connection() as con:
        metrics = _metrics_in_transaction(con, portfolio, dataset, latest)
        positions = []
        for row in con.execute("SELECT * FROM virtual_positions WHERE portfolio_id = ? ORDER BY symbol", (portfolio_id,)).fetchall():
            symbol = str(row["symbol"])
            quantity = _decimal(row["quantity"])
            positions.append({"symbol": symbol, "quantity": float(quantity), "average_cost": float(_decimal(row["cost_basis"]) / quantity) if quantity else 0.0, "cost_basis": float(_decimal(row["cost_basis"])), "price": float(prices.get(symbol, ZERO)), "value": float(quantity * prices.get(symbol, ZERO)), "dividends_received": float(_decimal(row["dividends_received"]))})
        details = {
            "mode": "PAPER_ONLY", "portfolio": portfolio, "metrics": metrics.as_dict(),
            "positions": positions, "orders": [dict(row) for row in con.execute("SELECT * FROM virtual_orders WHERE portfolio_id = ? ORDER BY created_at_utc DESC LIMIT 200", (portfolio_id,)).fetchall()],
            "operations": [dict(row) for row in con.execute("SELECT * FROM virtual_operations WHERE portfolio_id = ? ORDER BY session DESC, recorded_at_utc DESC LIMIT 200", (portfolio_id,)).fetchall()],
            "history": [dict(row) for row in con.execute("SELECT * FROM virtual_equity_snapshots WHERE portfolio_id = ? ORDER BY session ASC LIMIT 500", (portfolio_id,)).fetchall()],
            "latest_session": latest, "dataset": dataset.metadata,
            "limitations": ["Capital exclusivamente virtual; no broker ni ejecución real.", "El dataset raw de OHLC.io no demuestra disponibilidad point-in-time completa.", "La ejecución diferida EOD no equivale a un fill histórico realmente observable en tiempo real."],
        }
    return details


def get_portfolio_details(portfolio_id: str, *, mark: bool = True) -> dict[str, Any]:
    portfolio = get_portfolio(portfolio_id)
    if portfolio is None:
        raise VirtualPortfolioError("Cartera no encontrada.")
    dataset = load_temporal_dataset()
    if mark and portfolio["status"] == "ACTIVE":
        mark_portfolio(portfolio_id)
    return _detail_from_state(portfolio_id, dataset)


def virtual_portfolio_status() -> dict[str, Any]:
    initialize()
    return {
        "mode": "PAPER_ONLY",
        "portfolios": list_portfolios(),
        "stats": stats(),
        "definitions": [dict(item) for item in PORTFOLIO_DEFINITIONS],
        "canonical_models": canonical_model_map(),
        "canonical_model_audit": canonical_model_audit(),
        "activation": "manual_only",
        "prospective_cycle_modified": False,
        "broker_connected": False,
        "limitations": ["Las decisiones históricas no se convierten automáticamente en órdenes.", "Una cartera recién creada empieza INACTIVE con US$15 virtuales; activar no encola decisiones."],
    }


def audit_virtual_portfolios() -> dict[str, Any]:
    """Reconstruct ledger invariants without changing portfolio state."""

    initialize()
    issues: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    for portfolio in list_portfolios():
        portfolio_id = str(portfolio["portfolio_id"])
        initial = _decimal(portfolio["initial_cash"])
        cash = _decimal(portfolio["cash"])
        with connection() as con:
            positions = [dict(row) for row in con.execute("SELECT * FROM virtual_positions WHERE portfolio_id = ?", (portfolio_id,)).fetchall()]
            orders = [dict(row) for row in con.execute("SELECT * FROM virtual_orders WHERE portfolio_id = ?", (portfolio_id,)).fetchall()]
            operations = [dict(row) for row in con.execute("SELECT * FROM virtual_operations WHERE portfolio_id = ?", (portfolio_id,)).fetchall()]
        local_issues: list[str] = []
        if cash < ZERO:
            local_issues.append("negative_cash")
        reconstructed_cash = initial
        reconstructed_positions: dict[str, Decimal] = {}
        fees = ZERO
        for operation in operations:
            reconstructed_cash += _decimal(operation["cash_delta"])
            symbol = str(operation["symbol"])
            reconstructed_positions[symbol] = reconstructed_positions.get(symbol, ZERO) + _decimal(operation["position_delta"])
            fees += _decimal(operation["fee"])
        if abs(reconstructed_cash - cash) > MONEY_QUANTUM:
            local_issues.append("cash_reconstruction_mismatch")
        position_report: list[dict[str, Any]] = []
        for position in positions:
            quantity = _decimal(position["quantity"])
            symbol = str(position["symbol"])
            if quantity < ZERO:
                local_issues.append(f"negative_position:{symbol}")
            if abs(reconstructed_positions.get(symbol, ZERO) - quantity) > MONEY_QUANTUM:
                local_issues.append(f"position_reconstruction_mismatch:{symbol}")
            position_report.append({"symbol": symbol, "quantity": str(quantity)})
        marking_unavailable = False
        try:
            details = get_portfolio_details(portfolio_id, mark=False)
            metrics = details.get("metrics", {})
            equity = _decimal(metrics.get("equity", 0))
            cash_metric = _decimal(metrics.get("cash", 0))
            positions_value = _decimal(metrics.get("positions_value", 0))
            if abs(equity - (cash_metric + positions_value)) > MONEY_QUANTUM:
                local_issues.append("equity_identity_mismatch")
            if abs(cash_metric - cash) > MONEY_QUANTUM:
                local_issues.append("cash_metric_mismatch")
        except (OSError, RuntimeError, ValueError) as exc:
            if positions:
                metrics = {}
                equity = ZERO
                local_issues.append(f"detail_unavailable:{type(exc).__name__}")
            else:
                # With no positions the ledger identity is independently
                # verifiable from cash; market data is only needed to mark
                # non-empty positions.
                metrics = {"cash": float(cash), "positions_value": 0.0, "equity": float(cash), "total_fees": float(fees)}
                equity = cash
                marking_unavailable = True
        if abs(fees - _decimal(metrics.get("total_fees", fees))) > MONEY_QUANTUM:
            local_issues.append("fee_reconstruction_mismatch")
        if local_issues:
            issues.extend({"portfolio_id": portfolio_id, "issue": issue} for issue in sorted(set(local_issues)))
        reports.append({
            "portfolio_id": portfolio_id,
            "status": portfolio.get("status"),
            "initial_cash": str(initial),
            "cash": str(cash),
            "equity": str(equity),
            "positions": position_report,
            "orders": len(orders),
            "operations": len(operations),
            "reconstructed_cash": str(reconstructed_cash),
            "reconstructed_fees": str(fees),
            "marking_unavailable": marking_unavailable,
            "issues": sorted(set(local_issues)),
        })
    model_audit = canonical_model_audit()
    if model_audit.get("status") != "ok":
        issues.append({"scope": "models", "issue": "canonical_model_audit_blocked", "details": model_audit.get("conflicts", [])})
    return {
        "mode": "PAPER_ONLY",
        "status": "ok" if not issues else "blocked",
        "broker_connected": False,
        "issues": issues,
        "portfolios": reports,
        "canonical_model_audit": model_audit,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "reconstruction": "initial_cash + cash_delta = cash; equity = cash + marked_positions_value",
    }


def portfolio_details(portfolio_id: str) -> dict[str, Any]:
    return get_portfolio_details(portfolio_id)


def order_details(portfolio_id: str, order_id: str) -> dict[str, Any]:
    order = get_order(order_id)
    if order is None or str(order.get("portfolio_id")) != portfolio_id:
        raise VirtualPortfolioError("Orden virtual no encontrada en la cartera indicada.")
    with connection() as con:
        operation = con.execute("SELECT * FROM virtual_operations WHERE order_id = ?", (order_id,)).fetchone()
        events = con.execute("SELECT * FROM virtual_order_events WHERE order_id = ? ORDER BY event_at_utc", (order_id,)).fetchall()
    return {
        "mode": "PAPER_ONLY",
        "order": order,
        "operation": dict(operation) if operation else None,
        "events": [dict(event) for event in events],
        "decision": order.get("decision", {}),
        "limitations": ["La operación es exclusivamente virtual y no representa una orden enviada a un broker."],
    }


def eligible_decisions(portfolio_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
    """Return eligible source decisions without enqueuing or modifying them."""

    portfolio = get_portfolio(portfolio_id)
    if portfolio is None:
        raise VirtualPortfolioError("Cartera no encontrada.")
    records = _source_records(portfolio)
    canonical = portfolio.get("configuration", {}).get("canonical_models", {})
    with connection() as con:
        existing = {str(row["idempotency_key"]) for row in con.execute("SELECT idempotency_key FROM virtual_orders WHERE portfolio_id = ?", (portfolio_id,)).fetchall()}
    result: list[dict[str, Any]] = []
    for record in records.values():
        symbol = str(record.get("symbol", "")).upper()
        if symbol not in UNIVERSE:
            continue
        if portfolio["decision_source"] == "ml_forecast":
            selected = canonical.get(symbol, {}).get("model_id")
            if selected and str(record.get("model_id")) != str(selected):
                continue
        elif str(record.get("policy_version")) != str(portfolio["policy_version"]):
            continue
        identifier = _decision_id(record)
        target = _decision_target(record)
        key = f"{portfolio_id}:{identifier}:{target}"
        if not identifier or not target or key in existing:
            continue
        result.append({
            "decision_id": identifier,
            "symbol": symbol,
            "action": _decision_action(record),
            "created_at_utc": _decision_created_at(record),
            "observation_session": _decision_observed(record),
            "target_session": target,
            "model_id": record.get("model_id"),
            "model_version": record.get("model_version"),
            "dataset_id": record.get("dataset_id") or record.get("dataset", {}).get("dataset_id"),
            "dataset_sha256": record.get("dataset_sha256") or record.get("dataset", {}).get("sha256"),
        })
    return sorted(result, key=lambda item: (str(item["target_session"]), str(item["symbol"])))[: max(1, min(int(limit), 200))]

