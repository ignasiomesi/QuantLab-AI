"""Coordinación determinista y sólo informativa de los tres agentes.

Este módulo no coloca órdenes, no altera carteras y no llama a brokers.  Su
única responsabilidad es construir reportes alineados temporalmente y aplicar
una política conservadora, versionada y auditable.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
import hashlib
import json
from typing import Any, Mapping
from uuid import NAMESPACE_URL, uuid5

import joblib

from dataset_compatibility import check_logistic_compatibility
from market_regime import analyze_market_regime
from ml_agent import available_models, load_model, predict
from ml_features import FEATURE_WARMUP, feature_vector_for_observation
from ml_risk import apply_risk_policy
from news_agent_service import run_news_agent
from news_store import list_news
from news_temporal import parse_utc
from ml_store import artifact_path
from temporal_data import TemporalDataset


COORDINATOR_ID = "multiagent-coordinator"
COORDINATOR_VERSION = "multiagent-coordinator-v0.5.2"
COORDINATION_POLICY_VERSION = "conservative-context-v1"
PARTIAL_CONTEXT_POLICY_VERSION = "partial-context-v1"
SUPPORTED_POLICY_VERSIONS = (COORDINATION_POLICY_VERSION, PARTIAL_CONTEXT_POLICY_VERSION)
COORDINATION_MODE = "PAPER_COORDINATION"
SYMBOLS = ("AAPL", "MSFT", "NVDA")
VALID_ACTIONS = {"BUY", "SELL", "HOLD"}
DECISION_TYPES = {"BUY", "SELL", "HOLD", "ABSTAIN", "NO_DECISION"}


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _sha(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("La marca temporal debe incluir zona horaria UTC.")
    return parsed.astimezone(timezone.utc)


def _date(value: str | date) -> date:
    return value if isinstance(value, date) and not isinstance(value, datetime) else date.fromisoformat(str(value)[:10])


def _dataset_reference(dataset: TemporalDataset) -> dict[str, Any]:
    metadata = dataset.metadata
    return {
        "dataset_id": metadata.get("dataset_id"),
        "dataset_version": metadata.get("dataset_version"),
        "schema_version": metadata.get("schema_version"),
        "sha256": metadata.get("sha256"),
        "content_sha256": metadata.get("content_sha256"),
        "provider": metadata.get("provider"),
        "captured_at_utc": metadata.get("captured_at_utc"),
        "point_in_time_safe": bool(metadata.get("point_in_time_safe", False)),
        "point_in_time_status": metadata.get("point_in_time_status"),
    }


def _latest_row(dataset: TemporalDataset, symbol: str, observation_date: date) -> tuple[int, str] | None:
    candidates = [
        (index, str(row["date"]))
        for index, row in enumerate(dataset.rows)
        if str(row.get("date", "")) <= observation_date.isoformat()
    ]
    return candidates[-1] if candidates else None


def _model_for_symbol(symbol: str, requested_model_id: str | None = None) -> dict[str, Any] | None:
    models = [item for item in available_models() if str(item.get("symbol", "")).upper() == symbol]
    if requested_model_id:
        models = [item for item in models if str(item.get("model_id")) == requested_model_id]
    if not models:
        return None
    return sorted(models, key=lambda item: str(item.get("trained_at_utc", "")), reverse=True)[0]


def build_quantitative_report(
    *,
    dataset: TemporalDataset,
    symbol: str,
    observation_date: date,
    target_session: date,
    cutoff_utc: datetime,
    model_id: str | None = None,
) -> dict[str, Any]:
    symbol = symbol.upper()
    row_info = _latest_row(dataset, symbol, observation_date)
    metadata = _model_for_symbol(symbol, model_id)
    base = {
        "agent_id": "quantitative-ml",
        "agent_version": str(metadata.get("model_version", "unknown")) if metadata else "unavailable",
        "implementation": "supervised_ml_existing_model",
        "symbol": symbol,
        "decision_timestamp_utc": cutoff_utc.isoformat(),
        "target_session": target_session.isoformat(),
        "dataset": _dataset_reference(dataset),
        "predictive": True,
        "probabilities_calibrated": bool(metadata.get("confidence_calibrated", False)) if metadata else False,
        "temporal_integrity": {
            "future_data_used": False,
            "cutoff_utc": cutoff_utc.isoformat(),
            "observed_through": row_info[1] if row_info else None,
            "target_session": target_session.isoformat(),
        },
        "limitations": [
            "Las probabilidades del modelo existente no están calibradas como garantías.",
            "El dataset raw local no demuestra integridad point-in-time completa.",
        ],
    }
    if metadata is None:
        return {
            **base,
            "model_id": model_id or "unavailable",
            "model_version": "unavailable",
            "abstained": True,
            "abstention_reason": "No existe un modelo persistido compatible con el símbolo solicitado.",
            "prediction": None,
        }
    try:
        model_metadata, model = load_model(str(metadata["model_id"]))
        payload = joblib.load(artifact_path(str(metadata["model_id"])))
        compatibility = check_logistic_compatibility(
            metadata=model_metadata,
            model=model,
            payload=payload if isinstance(payload, dict) else {},
            inference_dataset=dataset,
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        compatibility = {
            "status": "not_demonstrable",
            "compatible": False,
            "reason_code": "model_validation_failed",
            "reason": "El artefacto del modelo no pudo validarse para inferencia incremental.",
            "automatic_retraining": False,
            "incremental_inference": False,
        }
    base["model_compatibility"] = compatibility
    if not compatibility.get("compatible"):
        return {
            **base,
            "model_id": metadata.get("model_id"),
            "model_version": metadata.get("model_version"),
            "abstained": True,
            "abstention_reason": str(compatibility.get("reason", "El modelo no es compatible con el snapshot de inferencia.")),
            "prediction": None,
        }
    if row_info is None or row_info[0] < FEATURE_WARMUP:
        return {
            **base,
            "model_id": metadata.get("model_id"),
            "model_version": metadata.get("model_version"),
            "abstained": True,
            "abstention_reason": "No hay suficientes sesiones históricas para construir las características.",
            "prediction": None,
        }
    try:
        features = feature_vector_for_observation(dataset, symbol, row_info[0])
        prediction = predict(model, features)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        # No se devuelve el texto de la excepción: algunos cargadores podrían
        # incluir rutas locales o detalles de infraestructura.
        return {
            **base,
            "model_id": metadata.get("model_id"),
            "model_version": metadata.get("model_version"),
            "abstained": True,
            "abstention_reason": "El modelo existente no pudo validarse para esta inferencia.",
            "prediction": None,
        }
    return {
        **base,
        "model_id": model_metadata["model_id"],
        "model_version": model_metadata["model_version"],
        "observed_through": row_info[1],
        "features": features,
        "prediction": prediction,
        "abstained": False,
        "abstention_reason": None,
    }


def build_news_report(
    *,
    symbol: str,
    cutoff_utc: datetime,
    max_age_hours: int = 48,
) -> dict[str, Any]:
    availability = _news_availability(symbol=symbol, cutoff_utc=cutoff_utc, max_age_hours=max_age_hours)
    try:
        report = run_news_agent(
            symbol=symbol,
            decision_timestamp_utc=cutoff_utc,
            agent="auto",
            mode="prospective",
            min_recent=1,
            max_age_hours=max_age_hours,
            limit=100,
        )
    except (OSError, ValueError, RuntimeError):
        return {
            "agent_id": "news-finbert",
            "agent_version": "unavailable",
            "implementation": "news_observatory_existing_agent",
            "symbol": symbol,
            "decision_timestamp_utc": cutoff_utc.isoformat(),
            "predictive": False,
            "abstained": True,
            "abstention_reason": "El observatorio no pudo producir un informe temporalmente verificable.",
            "sentiment": {"label": "ABSTAIN"},
            "news_considered": [],
            "data_used": {"news_count": 0},
            "availability": availability,
            "dataset": {"dataset_id": "news-observatory", "sha256": None},
            "temporal_integrity": {"future_data_used": False, "cutoff_utc": cutoff_utc.isoformat()},
        }
    considered = report.get("news_considered", [])
    digest_items = [
        {"news_id": item.get("news_id"), "first_observed_at_utc": item.get("first_observed_at_utc"), "published_at_utc": item.get("published_at_utc")}
        for item in considered
    ]
    report["dataset"] = {
        "dataset_id": "news-observatory",
        "sha256": _sha(digest_items),
        "point_in_time_safe": all(item.get("first_observed_at_utc") for item in considered),
    }
    report["temporal_integrity"] = {
        "future_data_used": False,
        "cutoff_utc": cutoff_utc.isoformat(),
        "first_observed_through": max(
            (str(item.get("first_observed_at_utc")) for item in considered if item.get("first_observed_at_utc")),
            default=None,
        ),
    }
    report["availability"] = availability
    return report


def _news_availability(*, symbol: str, cutoff_utc: datetime, max_age_hours: int) -> dict[str, Any]:
    """Classify stored news without changing the temporal eligibility rules."""

    cutoff = cutoff_utc.astimezone(timezone.utc)
    normalized = symbol.upper()
    all_items = list_news(limit=100)
    associated: list[dict[str, Any]] = []
    unassociated = 0
    for item in all_items:
        symbols = {str(value).upper() for value in item.get("related_symbols", [])}
        default_symbol = str(item.get("default_symbol") or "").upper()
        if normalized not in symbols and default_symbol != normalized:
            unassociated += 1
            continue
        associated.append(item)
    valid: list[dict[str, Any]] = []
    discarded: list[dict[str, Any]] = []
    counts: dict[str, int] = {}
    for item in associated:
        first = parse_utc(item.get("first_observed_at_utc"))
        published = parse_utc(item.get("published_at_utc"))
        reason: str | None = None
        if first is None:
            reason = "missing_first_observed_at"
        elif first > cutoff:
            reason = "observed_after_cutoff"
        elif published is not None and published > cutoff:
            reason = "published_after_cutoff"
        elif str(item.get("temporal_status")) == "publication_after_observation_invalid":
            reason = "temporal_inconsistency"
        elif cutoff - first > timedelta(hours=max_age_hours):
            reason = "stale_for_prospective_window"
        record = {
            "news_id": item.get("news_id"),
            "title": item.get("title"),
            "source_key": item.get("source_key"),
            "published_at_utc": item.get("published_at_utc"),
            "first_observed_at_utc": item.get("first_observed_at_utc"),
            "temporal_status": item.get("temporal_status"),
        }
        if reason:
            counts[reason] = counts.get(reason, 0) + 1
            record["discard_reason"] = reason
            discarded.append(record)
        else:
            valid.append(record)
    if unassociated:
        counts["symbol_not_associated"] = unassociated
    return {
        "symbol": normalized,
        "cutoff_utc": cutoff.isoformat(),
        "window_hours": max_age_hours,
        "associated_count": len(associated),
        "valid_count": len(valid),
        "discarded_count": len(discarded),
        "unassociated_count": unassociated,
        "valid": valid,
        "discarded": discarded,
        "discard_reasons": counts,
        "ingestion_errors": [],
    }


def build_market_report(
    *, dataset: TemporalDataset, symbol: str, observation_date: date, cutoff_utc: datetime | None = None
) -> dict[str, Any]:
    return analyze_market_regime(
        symbol=symbol,
        decision_date=observation_date,
        decision_timestamp_utc=cutoff_utc.isoformat() if cutoff_utc else None,
        dataset=dataset,
    )


def align_temporal_context(
    *,
    reports: Mapping[str, Mapping[str, Any]],
    cutoff_utc: datetime,
    observation_session: date,
    target_session: date,
    dataset: TemporalDataset,
    symbol: str | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    warnings: list[str] = []
    cutoff = cutoff_utc.astimezone(timezone.utc)
    if target_session <= observation_session:
        reasons.append("La sesión objetivo no es posterior a la observación.")
    dataset_hashes: dict[str, str] = {}
    for name in ("quantitative", "news", "market"):
        report = reports.get(name)
        if not report:
            reasons.append(f"Falta el informe del agente {name}.")
            continue
        if symbol and str(report.get("symbol", "")).upper() != symbol.upper():
            reasons.append(f"El informe {name} no identifica el activo esperado.")
        report_ts = report.get("decision_timestamp_utc")
        if report_ts:
            try:
                if _parse_utc(str(report_ts)) > cutoff:
                    reasons.append(f"El informe {name} fue generado después del corte temporal.")
            except ValueError:
                reasons.append(f"El informe {name} tiene una marca temporal inválida.")
        temporal = report.get("temporal_integrity") or {}
        if temporal.get("future_data_used") is True:
            reasons.append(f"El informe {name} declara uso de datos futuros.")
        observed = report.get("observed_through") or report.get("observed_session") or temporal.get("features_observed_through")
        if observed and str(observed) > observation_session.isoformat():
            reasons.append(f"El informe {name} observa datos posteriores a la sesión de corte.")
        if name == "news":
            for item in report.get("news_considered", []):
                first_seen = item.get("first_observed_at_utc")
                if not first_seen:
                    reasons.append("Una noticia no tiene first_observed_at_utc; se rechaza para coordinación.")
                    continue
                try:
                    if _parse_utc(str(first_seen)) > cutoff:
                        reasons.append("El informe de noticias contiene información conocida después del corte.")
                    published = item.get("published_at_utc")
                    if published and _parse_utc(str(published)) > cutoff:
                        reasons.append("El informe de noticias contiene una publicación futura respecto del corte.")
                except ValueError:
                    reasons.append("Una noticia contiene una marca temporal inválida.")
        reference = report.get("dataset") or {}
        digest = reference.get("sha256")
        if digest and name in {"quantitative", "market"}:
            dataset_hashes[name] = str(digest)
    if dataset_hashes and len(set(dataset_hashes.values())) != 1:
        reasons.append("Los agentes cuantitativo y de mercado no comparten el mismo hash de dataset.")
    if dataset_hashes and str(dataset.metadata.get("sha256")) not in set(dataset_hashes.values()):
        reasons.append("El hash declarado por un agente no coincide con el dataset cargado.")
    if not bool(dataset.metadata.get("point_in_time_safe", False)):
        warnings.append(str(dataset.metadata.get("point_in_time_warning", "El dataset no demuestra integridad point-in-time completa.")))
    return {
        "valid": not reasons,
        "cutoff_utc": cutoff.isoformat(),
        "observation_session": observation_session.isoformat(),
        "target_session": target_session.isoformat(),
        "dataset_hashes": dataset_hashes,
        "reasons": sorted(set(reasons)),
        "warnings": sorted(set(warnings)),
        "agent_temporal_status": {
            name: {
                "abstained": bool(report.get("abstained", False)),
                "decision_timestamp_utc": report.get("decision_timestamp_utc"),
            }
            for name, report in reports.items()
        },
    }


def _risk(
    *, action: str, probabilities: Mapping[str, Any] | None, cash: Decimal, held_quantity: Decimal | None, fee: Decimal
) -> dict[str, Any]:
    probabilities = probabilities or {"BUY": 0.0, "SELL": 0.0, "HOLD": 1.0}
    result = apply_risk_policy(
        predicted_action=action,
        probabilities=probabilities,
        cash=cash,
        held_quantity=held_quantity,
        fee=fee,
    )
    return {"action": result.action, "predicted_action": result.predicted_action, "confidence": result.confidence, "reason": result.reason}


def coordinate_reports(
    *,
    symbol: str,
    reports: Mapping[str, Mapping[str, Any]],
    alignment: Mapping[str, Any],
    cash: Decimal = Decimal("15.00"),
    held_quantity: Decimal | None = None,
    fee: Decimal = Decimal("0.02"),
    policy_version: str = COORDINATION_POLICY_VERSION,
) -> dict[str, Any]:
    if policy_version == PARTIAL_CONTEXT_POLICY_VERSION:
        return coordinate_reports_partial(
            symbol=symbol,
            reports=reports,
            alignment=alignment,
            cash=cash,
            held_quantity=held_quantity,
            fee=fee,
        )
    if policy_version != COORDINATION_POLICY_VERSION:
        raise ValueError(f"Política de coordinación no soportada: {policy_version}.")
    quantitative = reports.get("quantitative", {})
    news = reports.get("news", {})
    market = reports.get("market", {})
    prediction = quantitative.get("prediction") or {}
    quant_action = str(prediction.get("action", ""))
    probabilities = prediction.get("probabilities") or {}
    news_label = str((news.get("sentiment") or {}).get("label", "ABSTAIN"))
    market_uncertainty = str(market.get("uncertainty", "HIGH"))
    reasons: list[str] = []
    proposed = "NO_DECISION"
    state = "abstained"
    abstention_reason: str | None = None
    if not alignment.get("valid"):
        abstention_reason = "El contexto temporal no es válido: " + "; ".join(alignment.get("reasons", []))
    elif any(bool(reports.get(name, {}).get("abstained", False)) for name in ("quantitative", "news", "market")):
        abstention_reason = "Al menos un agente no dispone de evidencia suficiente para coordinar."
    elif quant_action not in VALID_ACTIONS:
        abstention_reason = "El agente cuantitativo no produjo una acción válida."
    elif news_label in {"ABSTAIN", "INSUFFICIENT_EVIDENCE"}:
        abstention_reason = "El observatorio no tiene evidencia textual suficiente en el corte temporal."
    elif news_label == "AMBIGUOUS":
        abstention_reason = "Las noticias contienen evidencia contradictoria; la política se abstiene."
    else:
        state = "decided"
        if quant_action == "HOLD":
            proposed = "HOLD"
            reasons.append("El agente cuantitativo propone HOLD; el coordinador no convierte contexto descriptivo en una orden.")
        elif market_uncertainty == "HIGH":
            proposed = "HOLD"
            reasons.append("La incertidumbre del régimen es HIGH; se bloquea una decisión direccional.")
        elif news_label == "NEUTRAL":
            proposed = "HOLD"
            reasons.append("La evidencia textual es NEUTRAL; no aporta soporte direccional suficiente.")
        elif (quant_action == "BUY" and news_label == "NEGATIVE") or (quant_action == "SELL" and news_label == "POSITIVE"):
            abstention_reason = "La señal cuantitativa y el contexto textual son contradictorios."
            state = "abstained"
        elif news_label not in {"POSITIVE", "NEGATIVE"}:
            abstention_reason = "El contexto textual no tiene una etiqueta direccional interpretable."
            state = "abstained"
        else:
            proposed = quant_action
            reasons.append("La dirección cuantitativa coincide con el contexto textual; el régimen sólo actúa como contexto de riesgo.")
    baseline = _risk(action=quant_action if quant_action in VALID_ACTIONS else "HOLD", probabilities=probabilities, cash=cash, held_quantity=held_quantity, fee=fee)
    if state == "abstained" or abstention_reason:
        final_decision = "NO_DECISION"
        risk = {"action": "NO_DECISION", "predicted_action": quant_action or "UNKNOWN", "confidence": 0.0, "reason": abstention_reason or "Contexto insuficiente."}
        decision_type = "ABSTAIN"
    else:
        risk = _risk(action=proposed, probabilities=probabilities, cash=cash, held_quantity=held_quantity, fee=fee)
        final_decision = str(risk["action"])
        decision_type = final_decision if final_decision in VALID_ACTIONS else "HOLD"
        if final_decision != proposed:
            reasons.append(f"La política de riesgo transforma {proposed} en {final_decision}: {risk['reason']}")
    return {
        "coordinator_id": COORDINATOR_ID,
        "coordinator_version": COORDINATOR_VERSION,
        "mode": COORDINATION_MODE,
        "policy_version": COORDINATION_POLICY_VERSION,
        "symbol": symbol.upper(),
        "proposed_action": proposed,
        "risk_decision": risk,
        "final_decision": final_decision,
        "decision_type": decision_type,
        "state": state,
        "abstained": decision_type == "ABSTAIN",
        "abstention_reason": abstention_reason,
        "baseline_agent_1": {
            "action": baseline["action"],
            "predicted_action": baseline["predicted_action"],
            "risk_reason": baseline["reason"],
            "same_virtual_context": True,
        },
        "explanation": reasons or [abstention_reason or "No se generó una decisión coordinada."],
        "evidence_agents": [name for name in ("quantitative", "news", "market") if reports.get(name) and not reports[name].get("abstained", False)],
        "missing_agents": [name for name in ("quantitative", "news", "market") if not reports.get(name) or reports[name].get("abstained", False)],
        "constraints": {
            "orders_submitted": False,
            "broker_connected": False,
            "capital_mode": "virtual_only",
            "cash": str(cash),
            "held_quantity": str(held_quantity),
            "fee": str(fee),
        },
    }


def coordinate_reports_partial(
    *,
    symbol: str,
    reports: Mapping[str, Mapping[str, Any]],
    alignment: Mapping[str, Any],
    cash: Decimal = Decimal("15.00"),
    held_quantity: Decimal | None = None,
    fee: Decimal = Decimal("0.02"),
) -> dict[str, Any]:
    """Experimental partial-context policy.

    The quantitative agent remains the only directional source. News may block
    a contradictory action and the GMM may block high uncertainty, but neither
    absent report creates a BUY or SELL signal.
    """

    quantitative = reports.get("quantitative", {})
    news = reports.get("news", {})
    market = reports.get("market", {})
    evidence_agents = [name for name in ("quantitative", "news", "market") if reports.get(name) and not reports[name].get("abstained", False)]
    missing_agents = [name for name in ("quantitative", "news", "market") if not reports.get(name) or reports[name].get("abstained", False)]
    prediction = quantitative.get("prediction") or {}
    quant_action = str(prediction.get("action", ""))
    probabilities = prediction.get("probabilities") or {}
    news_label = str((news.get("sentiment") or {}).get("label", "ABSTAIN"))
    market_uncertainty = str(market.get("uncertainty", "UNAVAILABLE"))
    reasons: list[str] = []
    abstention_reason: str | None = None
    proposed = "NO_DECISION"
    state = "abstained"
    if not alignment.get("valid"):
        abstention_reason = "El contexto temporal no es válido: " + "; ".join(alignment.get("reasons", []))
    elif not quantitative or quantitative.get("abstained", False):
        abstention_reason = "El agente cuantitativo es imprescindible como única fuente direccional."
    elif quant_action not in VALID_ACTIONS:
        abstention_reason = "El agente cuantitativo no produjo una acción válida."
    elif news and not news.get("abstained", False) and news_label == "AMBIGUOUS":
        abstention_reason = "El contexto textual disponible es contradictorio."
    elif news and not news.get("abstained", False) and ((quant_action == "BUY" and news_label == "NEGATIVE") or (quant_action == "SELL" and news_label == "POSITIVE")):
        abstention_reason = "La evidencia textual disponible contradice la señal cuantitativa."
    else:
        state = "decided_partial"
        proposed = "HOLD" if market_uncertainty == "HIGH" and quant_action != "HOLD" else quant_action
        if proposed == "HOLD" and quant_action != "HOLD":
            reasons.append("La incertidumbre HIGH del agente de mercado bloquea la dirección; se conserva HOLD.")
        elif missing_agents:
            reasons.append("Se utiliza contexto parcial; no se inventa evidencia para: " + ", ".join(missing_agents) + ".")
        else:
            reasons.append("Los tres informes están disponibles; el agente cuantitativo conserva la única dirección explícita.")
        if news_label in {"POSITIVE", "NEGATIVE"}:
            reasons.append("El sentimiento sólo se registra como contexto y no se transforma automáticamente en una orden.")
    baseline = _risk(action=quant_action if quant_action in VALID_ACTIONS else "HOLD", probabilities=probabilities, cash=cash, held_quantity=held_quantity, fee=fee)
    if abstention_reason:
        final_decision = "NO_DECISION"
        decision_type = "ABSTAIN"
        risk = {"action": "NO_DECISION", "predicted_action": quant_action or "UNKNOWN", "confidence": 0.0, "reason": abstention_reason}
    else:
        risk = _risk(action=proposed, probabilities=probabilities, cash=cash, held_quantity=held_quantity, fee=fee)
        final_decision = str(risk["action"])
        decision_type = final_decision if final_decision in VALID_ACTIONS else "HOLD"
        if final_decision != proposed:
            reasons.append(f"La política de riesgo transforma {proposed} en {final_decision}: {risk['reason']}")
    return {
        "coordinator_id": COORDINATOR_ID,
        "coordinator_version": COORDINATOR_VERSION,
        "mode": COORDINATION_MODE,
        "policy_version": PARTIAL_CONTEXT_POLICY_VERSION,
        "symbol": symbol.upper(),
        "proposed_action": proposed,
        "risk_decision": risk,
        "final_decision": final_decision,
        "decision_type": decision_type,
        "state": state,
        "abstained": decision_type == "ABSTAIN",
        "abstention_reason": abstention_reason,
        "evidence_agents": evidence_agents,
        "missing_agents": missing_agents,
        "baseline_agent_1": {
            "action": baseline["action"],
            "predicted_action": baseline["predicted_action"],
            "risk_reason": baseline["reason"],
            "same_virtual_context": True,
        },
        "explanation": reasons or [abstention_reason or "No se generó una decisión parcial."],
        "constraints": {
            "orders_submitted": False,
            "broker_connected": False,
            "capital_mode": "virtual_only",
            "cash": str(cash),
            "held_quantity": str(held_quantity),
            "fee": str(fee),
        },
    }


def decision_id_for(
    *, symbol: str, target_session: date, reports: Mapping[str, Mapping[str, Any]], alignment: Mapping[str, Any], coordination: Mapping[str, Any]
) -> str:
    stable = {
        "symbol": symbol.upper(),
        "target_session": target_session.isoformat(),
        "reports": _stable_projection(reports),
        "alignment": _stable_projection(alignment),
        "coordination": _stable_projection(coordination),
        "policy_version": str(coordination.get("policy_version", COORDINATION_POLICY_VERSION)),
    }
    return str(uuid5(NAMESPACE_URL, f"quantlab-ai:{_canonical(stable)}"))


def _stable_projection(value: Any) -> Any:
    # Una nueva ejecución del mismo contexto puede tener otro instante de
    # consulta sin constituir una nueva evidencia. Excluir estas marcas hace
    # que la clave UUID5 sea idempotente mientras no cambien los datos,
    # informes o política. Las marcas originales sí permanecen en el payload.
    volatile = {
        "created_at_utc",
        "persisted_at_utc",
        "generated_at_utc",
        "analyzed_at_utc",
        "analysis_id",
        "decision_timestamp_utc",
        "cutoff_utc",
        "first_observed_through",
    }
    if isinstance(value, Mapping):
        return {key: _stable_projection(item) for key, item in value.items() if key not in volatile}
    if isinstance(value, list):
        return [_stable_projection(item) for item in value]
    return value
