"""Servicio de aplicación del coordinador multiagente en PAPER_COORDINATION."""
from __future__ import annotations

from datetime import date, datetime, timezone
from decimal import Decimal
from typing import Any
from market_calendar import next_nyse_session
from market_regime_store import save_analysis
from multiagent_coordinator import (
    COORDINATOR_ID,
    COORDINATOR_VERSION,
    COORDINATION_MODE,
    COORDINATION_POLICY_VERSION,
    PARTIAL_CONTEXT_POLICY_VERSION,
    SUPPORTED_POLICY_VERSIONS,
    align_temporal_context,
    build_market_report,
    build_news_report,
    build_quantitative_report,
    coordinate_reports,
    decision_id_for,
)
from multiagent_coordinator_store import (
    cycle_stats,
    get_decision,
    get_decision_for_context,
    list_cycles,
    list_decisions,
    save_decision,
    stats,
)
from prospective import prospective_context
from temporal_data import load_temporal_dataset


def _cutoff(value: str | datetime | None, observed: date) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("cutoff_utc debe incluir zona horaria.")
    return parsed.astimezone(timezone.utc)


def _observation_date(dataset: Any, value: str | date | None) -> date:
    if value is None:
        return date.fromisoformat(str(dataset.rows[-1]["date"]))
    requested = value if isinstance(value, date) else date.fromisoformat(str(value)[:10])
    eligible = [date.fromisoformat(str(row["date"])) for row in dataset.rows if str(row["date"]) <= requested.isoformat()]
    if not eligible:
        raise ValueError("La fecha de observación es anterior al dataset disponible.")
    return eligible[-1]


def _target_date(dataset: Any, observed: date, value: str | date | None) -> date:
    target = next_nyse_session(observed) if value is None else (value if isinstance(value, date) else date.fromisoformat(str(value)[:10]))
    known = {str(row["date"]) for row in dataset.rows}
    if target <= observed:
        raise ValueError("La sesión objetivo debe ser posterior a la observación.")
    if target.isoformat() in known or target <= date.fromisoformat(str(dataset.rows[-1]["date"])):
        raise ValueError("La sesión objetivo ya está contenida en los datos conocidos; no se crea un pronóstico futuro.")
    return target


def run_coordinated_analysis(
    *,
    symbol: str,
    observation_date: str | date | None = None,
    target_session: str | date | None = None,
    cutoff_utc: str | datetime | None = None,
    model_id: str | None = None,
    cash: Decimal = Decimal("15.00"),
    held_quantity: Decimal = Decimal("0"),
    fee: Decimal = Decimal("0.02"),
    news_max_age_hours: int = 48,
    policy_version: str = COORDINATION_POLICY_VERSION,
) -> dict[str, Any]:
    normalized = symbol.upper()
    if policy_version not in SUPPORTED_POLICY_VERSIONS:
        raise ValueError(f"Política de coordinación no soportada: {policy_version}.")
    if normalized not in {"AAPL", "MSFT", "NVDA"}:
        raise ValueError("El coordinador sólo admite AAPL, MSFT y NVDA.")
    if cash < 0 or held_quantity < 0 or fee < 0:
        raise ValueError("El contexto virtual no puede contener valores negativos.")
    dataset = load_temporal_dataset()
    observed = _observation_date(dataset, observation_date)
    target = _target_date(dataset, observed, target_session)
    context = prospective_context(dataset, observation_date=observed)
    if target != context.target_date:
        raise ValueError("La sesión objetivo no coincide con la próxima sesión prospectiva validada.")
    existing_context = get_decision_for_context(normalized, target.isoformat(), policy_version)
    if existing_context is not None:
        return existing_context
    cutoff = _cutoff(cutoff_utc, observed)
    if cutoff.date() < observed:
        raise ValueError("El corte temporal no puede ser anterior a la sesión observada.")
    reports = {
        "quantitative": build_quantitative_report(
            dataset=dataset,
            symbol=normalized,
            observation_date=observed,
            target_session=target,
            cutoff_utc=cutoff,
            model_id=model_id,
        ),
        "news": build_news_report(symbol=normalized, cutoff_utc=cutoff, max_age_hours=news_max_age_hours),
        "market": build_market_report(
            dataset=dataset,
            symbol=normalized,
            observation_date=observed,
            cutoff_utc=cutoff,
        ),
    }
    # El análisis GMM es descriptivo y se conserva también en su almacén
    # original. Esto no modifica el ciclo prospectivo ni sus modelos.
    save_analysis(reports["market"])
    alignment = align_temporal_context(
        reports=reports,
        cutoff_utc=cutoff,
        observation_session=observed,
        target_session=target,
        dataset=dataset,
        symbol=normalized,
    )
    coordination = coordinate_reports(
        symbol=normalized,
        reports=reports,
        alignment=alignment,
        cash=cash,
        held_quantity=held_quantity,
        fee=fee,
        policy_version=policy_version,
    )
    decision_id = decision_id_for(
        symbol=normalized,
        target_session=target,
        reports=reports,
        alignment=alignment,
        coordination=coordination,
    )
    existing = get_decision(decision_id)
    if existing is not None:
        return existing
    payload = {
        "decision_id": decision_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "coordinator_id": COORDINATOR_ID,
        "coordinator_version": COORDINATOR_VERSION,
        "mode": COORDINATION_MODE,
        "symbol": normalized,
        "observation_session": observed.isoformat(),
        "cutoff_utc": cutoff.isoformat(),
        "target_session": target.isoformat(),
        "status": "pending",
        "final_decision": coordination["final_decision"],
        "decision_type": coordination["decision_type"],
        "policy_version": coordination["policy_version"],
        "reports": reports,
        "temporal_alignment": alignment,
        "coordination": coordination,
        "data_hashes": {
            name: (report.get("dataset") or {}).get("sha256")
            for name, report in reports.items()
        },
        "dataset": dataset.metadata,
        "comparison": {
            "baseline": "quantitative_agent_1_with_same_virtual_context",
            "observation_session": observed.isoformat(),
            "target_session": target.isoformat(),
            "virtual_cash": str(cash),
            "virtual_fee": str(fee),
            "virtual_held_quantity": str(held_quantity),
            "agent_1": coordination["baseline_agent_1"],
            "coordinator": {
                "final_decision": coordination["final_decision"],
                "financial_superiority_claimed": False,
            },
            "status": "decision_comparison_only_no_financial_outcome",
        },
        "outcome": None,
        "evaluation_id": None,
        "limitations": [
            "PAPER_COORDINATION no ejecuta órdenes ni altera posiciones.",
            "El dataset OHLC.io local no demuestra disponibilidad point-in-time completa.",
            "La comparación con Agent 1 queda pendiente de observaciones prospectivas confirmadas.",
        ],
    }
    saved, _ = save_decision(payload)
    return saved


def run_for_symbols(**kwargs: Any) -> dict[str, Any]:
    symbol = kwargs.pop("symbol", None)
    symbols = [str(symbol).upper()] if symbol else ["AAPL", "MSFT", "NVDA"]
    decisions: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for item in symbols:
        try:
            decisions.append(run_coordinated_analysis(symbol=item, **kwargs))
        except (OSError, ValueError, RuntimeError) as exc:
            errors.append({"symbol": item, "error": str(exc)})
    return {
        "mode": COORDINATION_MODE,
        "coordinator_id": COORDINATOR_ID,
        "coordinator_version": COORDINATOR_VERSION,
        "decisions": decisions,
        "errors": errors,
        "stats": stats(),
    }


def coordinator_status() -> dict[str, Any]:
    return {
        "mode": COORDINATION_MODE,
        "coordinator_id": COORDINATOR_ID,
        "coordinator_version": COORDINATOR_VERSION,
        "policy_version": COORDINATION_POLICY_VERSION,
        "supported_policies": [COORDINATION_POLICY_VERSION, PARTIAL_CONTEXT_POLICY_VERSION],
        "activated_in_prospective_cycle": False,
        "automation_configured": False,
        "orders_submitted": False,
        "broker_connected": False,
        "stats": stats(),
        "cycle_stats": cycle_stats(),
        "latest_cycle": (list_cycles(limit=1) or [None])[0],
        "decisions": list_decisions(limit=20),
        "limitations": [
            "El panel representa coordinación de papel; no significa que exista automatización activa.",
            "Los resultados financieros comparativos sólo podrán evaluarse cuando existan resultados prospectivos posteriores.",
        ],
    }
